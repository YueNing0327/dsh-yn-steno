"""Comprehensive Unit & Integration Tests for Steno 3.5.0 Retrieval + Rerank + Downstream GA Stack.

Covers:
  1. Exact SHA-256 & byte-size integrity of all 4 bundled pure-PyTorch `r5_d2` weights + fail-closed corruption checks.
  2. Strict lazy-torch import check (importing `reme.twinwake.steno_v3` and `r5_d2` NEVER imports `torch`).
  3. Env switch matrix (`STENO_35_GA_ENABLED`, `STENO_35_R5_D2_ENABLED`, `STENO_35_DOWNSTREAM_V2`, `STENO_35_RC2_ENABLED`)
     and 100% default-off (`3.4.1`) backward compatibility.
  4. `D2_H2` (205-d) numerical inference + auto-vs-explicit dual-pool bit-exactness + optional live reference parity
     (`max_abs_diff < 1e-6`, skipping gracefully when `torch` is unavailable).
  5. `S1_v2` post-`balanced_refill` `last-1` floor (slack append, unprotected tail swap, zero `dedup18` eviction,
     fail-closed under all-protected cap, and S1 Stage 1a handoff preservation).
  6. `S2a` multi-query (`q >= 2`) RRF unranked-filler exclusion + `dedup18` two-tier AdaGReS preservation & zero `q=1` diff.
  7. `S3_preframe` polar conflict-frame budget reservation keeping final packet strictly `<= 4,500` cl100k_base tokens.
  8. Unified `STENO_35_GA_ENABLED=1` end-to-end smoke test (both with and without `torch`) + native RB-10 preservation check.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from reme.twinwake.nextgen_v12 import (
    ENV_DOWNSTREAM_V2,
    ENV_FIX4_LEX_GRAPH,
    ENV_FRONTIER_ENABLED,
    ENV_FRONTIER_RECENCY_K,
    ENV_GA_ENABLED,
    ENV_MV_SEG_BOOST,
    ENV_MV_SIDECAR_PATH,
    ENV_P0B1_ENABLED,
    ENV_R5_D2_ENABLED,
    ENV_RC2_ENABLED,
    MultiPathConfig,
    is_downstream_v2_enabled,
    is_fix4_lex_graph_enabled,
    is_frontier_enabled,
    is_ga_enabled,
    is_p0b1_enabled,
    is_r5_d2_enabled,
    is_rc2_enabled,
    steno_35_mode_override,
)
from reme.twinwake.nextgen_v12 import v12_bridge
from reme.twinwake.steno_v3 import (
    ChannelKind,
    EvidenceItem,
    PipelineProfile,
    SpanRef,
    StenoV3Pipeline,
    run_reme_multi_with_steno_v3,
    run_reme_with_steno_v3,
    score_evidence_with_r4,
)
from reme.twinwake.steno_v3.balanced_refill import apply_s1_v2_post_refill
from reme.twinwake.steno_v3.debiased_reranker import DEFAULT_R4_PROD_PATH, DebiasedV12Scorer
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l2_adjudicator import adjudicate, latest_authorized_dialogue_id
from reme.twinwake.steno_v3.l3_arbiter import arbitrate_and_pack
from reme.twinwake.steno_v3.l4_renderer import commit_and_render, count_tokens
from reme.twinwake.steno_v3.pipeline import _fuse_dialogue_channels
from reme.twinwake.steno_v3.r5_d2 import (
    D2_H2_SHA256,
    DEFAULT_WEIGHTS_DIR,
    DELTA_SHA256,
    EXPECTED_WEIGHT_SHA256,
    EXPECTED_WEIGHT_SIZES,
    FULL_SHA256,
    PRIOR_SHA256,
    D2H2Scorer,
    is_r5_d2_available,
    is_torch_available,
    latest_authorized_evidence_id,
    protect_latest_authorized_in_handoff,
    reset_d2_h2_scorer_cache,
    sha256_file,
    verify_weights_dir,
)


def _clear_ga_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        ENV_GA_ENABLED,
        ENV_R5_D2_ENABLED,
        ENV_DOWNSTREAM_V2,
        ENV_RC2_ENABLED,
        ENV_FRONTIER_ENABLED,
        ENV_P0B1_ENABLED,
        ENV_FIX4_LEX_GRAPH,
        ENV_FRONTIER_RECENCY_K,
        ENV_MV_SIDECAR_PATH,
        ENV_MV_SEG_BOOST,
    ):
        monkeypatch.delenv(key, raising=False)


def _unit_vec(seed: int, dim: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_evidence_map(n: int = 24, dim: int = 1024) -> tuple[dict[str, SimpleNamespace], np.ndarray, datetime]:
    base_dt = datetime(2025, 3, 1, 9, 0, 0, tzinfo=timezone.utc)
    q_vec = _unit_vec(9001, dim)
    topics = [
        ("Atlas budget plan was updated to 4200 dollars for Q2.", "Noted, the Atlas Q2 budget is now 4200 dollars."),
        ("Orion migration deadline moved from April 3 to April 18.", "Updated Orion migration deadline to April 18."),
        ("I have never used Terraform for staging deployments.", "Understood, Terraform has not been used on staging."),
        ("Yesterday I used Terraform to deploy the staging cluster.", "Logged your Terraform staging deployment."),
        ("Weekly sync notes on cache latency and shard rebalancing.", "Recorded weekly sync notes on latency."),
        ("Travel booking to Osaka confirmed for May 12.", "Confirmed Osaka travel itinerary for May 12."),
    ]
    ev_map: dict[str, SimpleNamespace] = {}
    for i in range(1, n + 1):
        dt = base_dt + timedelta(hours=i * 3)
        u_txt, a_txt = topics[(i - 1) % len(topics)]
        u_full = f"[Turn {i}] {u_txt}"
        a_full = f"{a_txt} Ref code R{i:03d}."
        sess = f"sess_{(i - 1) // 4 + 1}"
        # Blend query vector into relevant turns so dense scores have realistic spread
        v = _unit_vec(100 + i, dim)
        if (i - 1) % len(topics) in (0, 1):
            v = (0.65 * q_vec + 0.35 * v).astype(np.float32)
            v = v / np.linalg.norm(v)
        src = {
            "source_id": f"c{i}",
            "path": f"sessions/{sess}.jsonl",
            "session": sess,
            "session_id": sess,
            "turn": i,
            "time": dt.isoformat(),
            "start_line": i,
            "end_line": i,
            "utterances": [
                {"speaker": "user", "text": u_full},
                {"speaker": "assistant", "text": a_full},
            ],
        }
        ev_map[f"c{i}"] = SimpleNamespace(
            source=src,
            body=u_full,
            chunk=SimpleNamespace(id=f"c{i}", path=src["path"], embedding=v, metadata={}),
            first_time=dt,
            last_time=dt,
        )
    now = base_dt + timedelta(hours=(n + 2) * 3)
    return ev_map, q_vec, now


def _make_item(
    item_id: str,
    *,
    score: float,
    turn: int,
    user_text: str,
    assistant_text: str = "",
    timestamp: str | None = None,
    metadata: dict | None = None,
    channel: ChannelKind = ChannelKind.DIALOGUE,
) -> EvidenceItem:
    ts = timestamp or f"2025-03-01T{turn % 24:02d}:00:00+00:00"
    text = f"用户：{user_text}\n助手：{assistant_text}" if assistant_text else f"用户：{user_text}"
    return EvidenceItem(
        item_id=item_id,
        channel=channel,
        text=text,
        user_text=user_text,
        assistant_text=assistant_text,
        score=score,
        span=SpanRef(
            root_id=item_id,
            path="sessions/s1.jsonl",
            start_line=turn,
            end_line=turn,
            source_version="v1",
        ),
        turn=turn,
        timestamp=ts,
        known_at=ts,
        session_id="s1",
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# 1. Weight SHA-256 Integrity & Fail-Closed Checks
# ---------------------------------------------------------------------------


def test_r5_d2_bundled_weights_sha256_integrity(tmp_path: Path) -> None:
    expected = {
        "prior.pt": PRIOR_SHA256,
        "delta.pt": DELTA_SHA256,
        "full.pt": FULL_SHA256,
        "d2_h2.pt": D2_H2_SHA256,
    }
    assert dict(EXPECTED_WEIGHT_SHA256) == expected
    digests = verify_weights_dir(DEFAULT_WEIGHTS_DIR)
    assert digests == expected
    for fname, exp_size in EXPECTED_WEIGHT_SIZES.items():
        p = DEFAULT_WEIGHTS_DIR / fname
        assert p.is_file()
        assert p.stat().st_size == exp_size
        assert sha256_file(p) == expected[fname]

    # Fail-closed on corrupted byte in any weight file
    bad_dir = tmp_path / "corrupt_weights"
    shutil.copytree(DEFAULT_WEIGHTS_DIR, bad_dir)
    d2_path = bad_dir / "d2_h2.pt"
    raw = bytearray(d2_path.read_bytes())
    raw[-1] ^= 0xFF
    d2_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_weights_dir(bad_dir)

    # Fail-closed on missing weight file
    (bad_dir / "full.pt").unlink()
    with pytest.raises(ValueError, match="Missing R5 D2_H2 weight file"):
        verify_weights_dir(bad_dir)


# ---------------------------------------------------------------------------
# 2. Lazy Torch Import & Env Switch Matrix + Default 3.4.1 Compatibility
# ---------------------------------------------------------------------------


def test_lazy_torch_import_in_fresh_subprocess() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        "import reme.twinwake.steno_v3; "
        "import reme.twinwake.steno_v3.r5_d2; "
        "import reme.twinwake.steno_v3.debiased_reranker; "
        "assert 'torch' not in sys.modules, 'torch must not be imported eagerly!'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"Lazy import check failed: {res.stderr}"


def test_ga_env_switch_matrix_and_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    # Default: all 3.5 GA switches OFF
    assert not is_ga_enabled()
    assert not is_rc2_enabled()
    assert not is_frontier_enabled()
    assert not is_p0b1_enabled()
    assert not is_fix4_lex_graph_enabled()
    assert not is_r5_d2_enabled()
    assert not is_downstream_v2_enabled()

    # Granular switches work independently
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    assert is_downstream_v2_enabled()
    assert not is_r5_d2_enabled()
    assert not is_rc2_enabled()
    monkeypatch.delenv(ENV_DOWNSTREAM_V2)

    monkeypatch.setenv(ENV_R5_D2_ENABLED, "1")
    assert is_r5_d2_enabled()
    assert not is_downstream_v2_enabled()
    assert not is_rc2_enabled()
    monkeypatch.delenv(ENV_R5_D2_ENABLED)

    # Unified STENO_35_GA_ENABLED=1 enables RC2 + D2_H2 + S123a_v2_pr together
    monkeypatch.setenv(ENV_GA_ENABLED, "1")
    assert is_ga_enabled()
    assert is_rc2_enabled()
    assert is_frontier_enabled()
    assert is_p0b1_enabled()
    assert is_fix4_lex_graph_enabled()
    assert is_r5_d2_enabled()
    assert is_downstream_v2_enabled()

    # Explicit =0 overrides still respected under GA=1
    monkeypatch.setenv(ENV_R5_D2_ENABLED, "0")
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "0")
    assert not is_r5_d2_enabled()
    assert not is_downstream_v2_enabled()
    assert is_rc2_enabled()

    # ContextVar override never mutates os.environ
    with steno_35_mode_override({ENV_GA_ENABLED: "0", ENV_RC2_ENABLED: "0"}):
        assert not is_rc2_enabled()
    assert is_rc2_enabled()
    assert os.environ.get(ENV_GA_ENABLED) == "1"


def test_pruner_v3_excluded_and_rb10_preserved() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    twinwake_dir = repo_root / "reme" / "twinwake"
    assert not list(twinwake_dir.rglob("*retention_v3*")), "Pruner V3 must stay strictly out of the repo"
    rb10_weights = twinwake_dir / "rb_v10_distill_bala" / "weights" / "student_pruner_stacked_gbdt_500k1m_ood.json"
    assert rb10_weights.is_file(), "Native RB-10 pruner weights must remain intact"


# ---------------------------------------------------------------------------
# 3. S1_v2 Unit Tests (Stage 1a Handoff + Post-balanced_refill Floor)
# ---------------------------------------------------------------------------


def test_s1_stage1a_handoff_preserves_last_id_without_touching_head() -> None:
    pool_ids = [f"t{i}" for i in range(1, 141)]
    raw_scores = [float(140 - i) * 0.05 for i in range(140)]
    base_120: dict[str, float] = {}
    for rank in range(18):
        base_120[f"t{rank + 1}"] = 100.0 - 0.1 * rank
    for i in range(18, 120):
        base_120[f"t{i + 1}"] = raw_scores[i]

    assert "t140" not in base_120
    out = protect_latest_authorized_in_handoff(
        base_120,
        pool_ids=pool_ids,
        raw_scores=raw_scores,
        authorized_last_id="t140",
        head_k=18,
    )
    assert len(out) == 120
    assert "t140" in out
    assert out["t140"] == pytest.approx(raw_scores[139])
    # Top-18 head strictly untouched
    for rank in range(18):
        assert out[f"t{rank + 1}"] == pytest.approx(100.0 - 0.1 * rank)
    # Lowest tail slot (t120) evicted
    assert "t120" not in out


def test_s1_v2_post_refill_slack_append_and_zero_dedup18_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    # Build 28 short turns (triggers dynamic_primary_k > max_primary=12); mark r28 as NOT in p3_recent
    # by making r28 an older-bucketed or non-recent-flagged case via tight-slack direct post-refill + pipeline test:
    # In pipeline, when r1..r20 fill most of the budget, p3_recent drops r28; S1_v2 then recovers r28 cleanly!
    raw_records = []
    for i in range(1, 29):
        ts = f"2025-03-{i:02d}T10:00:00+00:00"
        if i < 28:
            body = f"Atlas item {i} note about metric alpha {i} with concise status update."
        else:
            body = "Closing turn ZZZ."
        raw_records.append(
            {
                "id": f"r{i}",
                "path": "sessions/s1.jsonl",
                "start_line": i,
                "end_line": i,
                "session": "s1",
                "turn": i,
                "timestamp": ts,
                "known_at": ts,
                "user": body,
                "assistant": f"Ack turn {i}.",
                "text": f"用户：{body}\n助手：Ack turn {i}.",
            }
        )
    # Give r1..r27 higher external scores and r28 lowest so L2 dynamic-K (cap=20) drops r28 from primary.
    ext_scores = {f"r{i}": 100.0 - i * 0.5 for i in range(1, 28)}
    ext_scores["r28"] = -5.0
    vec_scores = {f"r{i}": 0.25 for i in range(1, 29)}

    # Set budget so p1_primary (r1..r20) fits cleanly with small slack, while p3_neighbors/recent cannot fit
    # r28 until S1_v2 swaps 1 unprotected tail slot (or appends into slack when p3_recent is empty).
    profile_probe = PipelineProfile(
        total_budget=4500,
        supplement_floor=0,
        max_primary=12,
        max_primary_cap=20,
        dynamic_primary_k=True,
        include_contract=True,
    )
    probe = StenoV3Pipeline(profile=profile_probe).run(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=(),
    )
    assert probe.commit_ok
    assert len(probe.plan.p1_primary) == 20
    # Compute exact token budget that fits all 20 primaries (minus ~15 tokens slack so p3_recent cannot admit r28)
    p1_only_view = build_authorized_view(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        profile=profile_probe,
    )
    p1_only_rec = commit_and_render(
        p1_only_view,
        replace(probe.plan, p2_verbatim=(), p2_date_clues=(), p2_events=(), p2_broad=(), p3_neighbors=(), p3_recent=()),
        l1_counts=probe.trace.l1_channel_counts,
        l2_primary_ids=probe.trace.l2_primary_ids,
        l2_dropped=probe.trace.l2_dropped,
    )
    tight_profile = replace(profile_probe, total_budget=p1_only_rec.final_tokens + 4)

    # Default (env unset): S1_v2 OFF -> r28 is NOT delivered in ANY channel
    rec_default = StenoV3Pipeline(profile=tight_profile).run(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=(),
    )
    assert rec_default.commit_ok
    default_all_ids = [
        it.item_id
        for it in (
            *rec_default.plan.p1_primary,
            *rec_default.plan.p1_anchored,
            *rec_default.plan.p2_verbatim,
            *rec_default.plan.p2_events,
            *rec_default.plan.p2_broad,
            *rec_default.plan.p3_neighbors,
            *rec_default.plan.p3_recent,
        )
    ]
    assert "r28" not in default_all_ids

    # STENO_35_DOWNSTREAM_V2=1: S1_v2 recovers r28 cleanly within hard budget without touching Top-12 head!
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    rec_v2 = StenoV3Pipeline(profile=tight_profile).run(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=(),
    )
    assert rec_v2.commit_ok
    assert rec_v2.final_tokens <= tight_profile.total_budget
    v2_p1_ids = [it.item_id for it in rec_v2.plan.p1_primary]
    assert "r28" in v2_p1_ids
    # Top-12 protected head strictly untouched
    for head_it in rec_default.plan.p1_primary[:12]:
        assert head_it.item_id in v2_p1_ids

    # Also test Slack Append (0 evictions) directly via apply_s1_v2_post_refill when slack exists
    slack_view = build_authorized_view(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        profile=replace(profile_probe, total_budget=p1_only_rec.final_tokens + 200),
    )
    last_item = _make_item(
        "r28",
        score=-5.0,
        turn=28,
        user_text="Closing turn ZZZ.",
        assistant_text="Ack turn 28.",
        timestamp="2025-03-28T10:00:00+00:00",
    )
    adj_slack = SimpleNamespace(
        primary_items=probe.plan.p1_primary,
        ranking_notes={"_s1_v2_last_item": last_item},
    )
    slack_out = apply_s1_v2_post_refill(slack_view, p1_only_rec, adj_slack)
    assert slack_out.commit_ok
    assert [it.item_id for it in slack_out.plan.p1_primary] == [it.item_id for it in probe.plan.p1_primary] + ["r28"]
    assert "s1_recency_floor_evicted" not in slack_out.plan.dropped_reasons.values()

    # Now verify zero dedup18 eviction under tight budget:
    # Mark all items at idx < len-1 as `_mq_head_tier=True`, leaving only the very last tail slot unprotected
    view = build_authorized_view(
        query="Atlas metric alpha",
        raw_records=raw_records,
        now="2025-03-29T10:00:00+00:00",
        profile=replace(profile_probe, total_budget=p1_only_rec.final_tokens + 2),
    )
    protected_p1 = tuple(
        replace(it, metadata={**it.metadata, "_mq_head_tier": True}) if idx < len(probe.plan.p1_primary) - 1 else it
        for idx, it in enumerate(probe.plan.p1_primary)
    )
    adj_fake = SimpleNamespace(
        primary_items=protected_p1,
        ranking_notes={"_s1_v2_last_item": last_item},
    )
    tight_plan = replace(
        probe.plan,
        p1_primary=protected_p1,
        p2_verbatim=(),
        p2_date_clues=(),
        p2_events=(),
        p2_broad=(),
        p3_neighbors=(),
        p3_recent=(),
    )
    tight_rec = commit_and_render(
        view,
        tight_plan,
        l1_counts=probe.trace.l1_channel_counts,
        l2_primary_ids=probe.trace.l2_primary_ids,
        l2_dropped=probe.trace.l2_dropped,
    )
    assert tight_rec.commit_ok
    swapped = apply_s1_v2_post_refill(view, tight_rec, adj_fake)
    swapped_ids = [it.item_id for it in swapped.plan.p1_primary]
    assert swapped.commit_ok
    assert swapped.final_tokens <= view.profile.total_budget
    assert "r28" in swapped_ids
    # Every protected item (0..len-2) survived untouched; only unprotected last slot was evicted
    for p_it in protected_p1[:-1]:
        assert p_it.item_id in swapped_ids
    assert swapped.plan.dropped_reasons.get(protected_p1[-1].item_id) == "s1_recency_floor_evicted"

    # If ALL items are protected (`_mq_head_tier=True`), S1_v2 MUST fail-closed and evict ZERO items
    all_protected_p1 = tuple(
        replace(it, metadata={**it.metadata, "_mq_head_tier": True}) for it in probe.plan.p1_primary
    )
    adj_all_prot = SimpleNamespace(primary_items=all_protected_p1, ranking_notes={"_s1_v2_last_item": last_item})
    all_prot_rec = commit_and_render(
        view,
        replace(tight_plan, p1_primary=all_protected_p1),
        l1_counts=probe.trace.l1_channel_counts,
        l2_primary_ids=probe.trace.l2_primary_ids,
        l2_dropped=probe.trace.l2_dropped,
    )
    unchanged = apply_s1_v2_post_refill(view, all_prot_rec, adj_all_prot)
    assert [it.item_id for it in unchanged.plan.p1_primary] == [it.item_id for it in all_protected_p1]


# ---------------------------------------------------------------------------
# 4. S2a Unit Tests (Multi-Query q>=2 RRF + Two-Tier AdaGReS & Zero q=1 Diff)
# ---------------------------------------------------------------------------


def test_s2a_multi_query_head_tier_preservation_and_unranked_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    # Construct 3 queries:
    # - `h_q1` is rank #10 (inside dedup18 head) ONLY in query 1
    # - `tail_noise` is rank #80 in all 3 queries (accumulates 3-query RRF mass!)
    # - `unranked_filler` is NOT in eff_ext at all, only has L1 score > 0 across all 3 queries
    max_primary = 18
    per_q = []
    for qi in range(3):
        items = []
        ext: dict[str, float] = {}
        for r in range(90):
            cid = f"q{qi}_item{r}"
            if r == 10 and qi == 1:
                cid = "h_q1"
            elif r == 80:
                cid = "tail_noise"
            it = _make_item(cid, score=1.0, turn=r + 1, user_text=f"Topic text {cid}")
            items.append(it)
            ext[cid] = 100.0 - 0.1 * r if r < max_primary else (10.0 - 0.05 * r)
        # Unranked L1 filler present in all 3 queries (not in ext!)
        items.append(_make_item("unranked_filler", score=0.95, turn=500, user_text="Unranked filler text"))
        per_q.append((items, ext))

    # Baseline (S2a OFF): unranked_filler gets positive RRF score and tail_noise beats h_q1!
    fused_base, ext_base = _fuse_dialogue_channels(per_q, max_primary=max_primary, downstream_v2=False)
    base_by_id = {it.item_id: it for it in fused_base}
    assert base_by_id["unranked_filler"].score > 0.0
    assert base_by_id["tail_noise"].score > base_by_id["h_q1"].score
    assert not base_by_id["h_q1"].metadata.get("_mq_head_tier")

    # S2a ON: unranked_filler gets 0.0 (excluded from RRF) and h_q1 strictly beats tail_noise!
    fused_s2a, ext_s2a = _fuse_dialogue_channels(per_q, max_primary=max_primary, downstream_v2=True)
    s2a_by_id = {it.item_id: it for it in fused_s2a}
    assert s2a_by_id["unranked_filler"].score == 0.0
    assert "unranked_filler" not in (ext_s2a or {})
    assert s2a_by_id["h_q1"].metadata.get("_mq_head_tier") is True
    assert not s2a_by_id["tail_noise"].metadata.get("_mq_head_tier")
    assert s2a_by_id["h_q1"].score > s2a_by_id["tail_noise"].score

    # Verify L2 two-tier AdaGReS keeps ALL `_mq_head_tier` items up to eff_top_k ahead of orthogonal tail noise
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    profile = PipelineProfile(max_primary=12, max_primary_cap=36, dynamic_primary_k=True, dedup_alpha=0.25)
    view = build_authorized_view(query="q0 ; q1 ; q2", raw_records=[], profile=profile)
    # 35 head-tier items (all similar text) + 10 orthogonal tail items; anchor_n=30 would clamp #31..35 without S2a
    head_items = [
        _make_item(
            f"head_{i}",
            score=0.25 - i * 0.002,
            turn=i + 1,
            user_text=f"Shared Atlas cluster note detail {i}",
            metadata={"_mq_head_tier": True},
        )
        for i in range(34)
    ]
    tail_items = [
        _make_item(
            f"tail_{i}",
            score=0.05 - i * 0.001,
            turn=100 + i,
            user_text=f"Completely unique unrelated banana giraffe volcano {i}",
        )
        for i in range(10)
    ]
    all_items = head_items + tail_items
    ext_map = {it.item_id: it.score for it in all_items}
    adj = adjudicate(
        view,
        dialogue_items=all_items,
        verbatim_items=(),
        event_items=(),
        broad_items=(),
        neighbor_items=(),
        recent_items=(),
        external_rank_scores=ext_map,
    )
    chosen_ids = [it.item_id for it in adj.primary_items]
    assert len(chosen_ids) == 36
    # All 34 head items survive ahead of the 2 remaining tail slots
    assert all(f"head_{i}" in chosen_ids[:34] for i in range(34))


def test_s2a_zero_collateral_diff_on_single_query(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    raw_records = [
        {
            "id": f"s{i}",
            "path": "sessions/s1.jsonl",
            "start_line": i,
            "end_line": i,
            "session": "s1",
            "turn": i,
            "timestamp": f"2025-03-{i:02d}T10:00:00+00:00",
            "known_at": f"2025-03-{i:02d}T10:00:00+00:00",
            "user": f"Project Orion status update {i} with milestone alpha.",
            "assistant": f"Logged update {i}.",
            "text": f"用户：Project Orion status update {i} with milestone alpha.\n助手：Logged update {i}.",
        }
        for i in range(1, 10)
    ]
    ext = {f"s{i}": 10.0 - i * 0.2 for i in range(1, 10)}
    pipe = StenoV3Pipeline(profile=PipelineProfile(max_primary=12, dynamic_primary_k=False))

    r_off = pipe.run_multi_query(
        queries=["Orion milestone alpha"],
        raw_records=raw_records,
        now="2025-03-20T00:00:00+00:00",
        external_rank_scores_list=[ext],
        r4_ids=(),
    )
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    r_on = pipe.run_multi_query(
        queries=["Orion milestone alpha"],
        raw_records=raw_records,
        now="2025-03-20T00:00:00+00:00",
        external_rank_scores_list=[ext],
        r4_ids=(),
    )
    assert r_off.text == r_on.text
    assert [it.item_id for it in r_off.plan.p1_primary] == [it.item_id for it in r_on.plan.p1_primary]


# ---------------------------------------------------------------------------
# 5. S3_preframe Unit Tests (Polar Conflict-Frame Budget Reserve <= 4,500)
# ---------------------------------------------------------------------------


def test_s3_preframe_reserves_conflict_frame_budget_under_hard_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    query = "Have I ever used Terraform on staging?"
    # Build two contradicting items + enough filler dialogue items to pack tightly up to budget=2000
    c_pos = _make_item(
        "c_pos",
        score=100.0,
        turn=1,
        user_text="Yesterday I used Terraform on staging cluster for the blue-green deployment.",
        assistant_text="Great, logged your Terraform staging deployment.",
        timestamp="2025-03-01T10:00:00+00:00",
    )
    c_neg = _make_item(
        "c_neg",
        score=99.9,
        turn=2,
        user_text="I have never used Terraform on staging cluster before.",
        assistant_text="Noted your statement regarding Terraform on staging.",
        timestamp="2025-03-02T10:00:00+00:00",
    )
    fillers = [
        _make_item(
            f"f{i}",
            score=90.0 - i * 0.5,
            turn=i + 3,
            user_text=(
                f"Unrelated engineering note {i}: reviewing quarterly telemetry metrics, cache hit ratios, "
                f"disk throughput benchmarks, queue depths, and deployment checklists across cluster shard {i}. "
                f"Additional context paragraph with build artifact hash A{i:04d} and verification steps."
            ),
            assistant_text=f"Acknowledged telemetry review item {i} for shard {i}.",
            timestamp=f"2025-03-{(i % 20) + 3:02d}T10:00:00+00:00",
        )
        for i in range(1, 35)
    ]

    # Pick a tight budget where baseline packs so full that L4 silently drops the conflict frame
    target_budget = 2100
    profile = PipelineProfile(
        total_budget=target_budget,
        max_primary=36,
        max_primary_cap=36,
        dynamic_primary_k=False,
        include_contract=True,
        enable_compression_proposals=False,
    )
    view = build_authorized_view(query=query, raw_records=[], profile=profile)
    adj = adjudicate(
        view,
        dialogue_items=[c_pos, c_neg, *fillers],
        verbatim_items=(),
        event_items=(),
        broad_items=(),
        neighbor_items=(),
        recent_items=(),
    )

    # First confirm baseline (S3 OFF) packs right up to target_budget and drops conflict frame
    plan_off = arbitrate_and_pack(view, adj)
    rec_off = commit_and_render(
        view,
        plan_off,
        l1_counts={"dialogue": len(fillers) + 2},
        l2_primary_ids=tuple(it.item_id for it in adj.primary_items),
        l2_dropped=adj.dropped_reasons,
    )
    assert rec_off.commit_ok
    assert rec_off.final_tokens <= target_budget
    # Tune budget precisely to rec_off.final_tokens + 4 so conflict frame overflows without S3_preframe
    tight_budget = max(1750, rec_off.final_tokens + 4)
    view_tight = replace(view, profile=replace(profile, total_budget=tight_budget))
    plan_tight_off = arbitrate_and_pack(view_tight, adj)
    rec_tight_off = commit_and_render(
        view_tight,
        plan_tight_off,
        l1_counts={"dialogue": len(fillers) + 2},
        l2_primary_ids=tuple(it.item_id for it in adj.primary_items),
        l2_dropped=adj.dropped_reasons,
    )
    assert rec_tight_off.commit_ok
    assert "[Potential Self-Contradiction Detected" not in rec_tight_off.text

    # Now enable S3_preframe (STENO_35_DOWNSTREAM_V2=1): conflict frame is preserved AND <= tight_budget!
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    plan_on = arbitrate_and_pack(view_tight, adj)
    rec_on = commit_and_render(
        view_tight,
        plan_on,
        l1_counts={"dialogue": len(fillers) + 2},
        l2_primary_ids=tuple(it.item_id for it in adj.primary_items),
        l2_dropped=adj.dropped_reasons,
    )
    assert rec_on.commit_ok
    assert rec_on.final_tokens <= tight_budget <= 4500
    assert count_tokens(rec_on.text) <= tight_budget
    assert "[Potential Self-Contradiction Detected" in rec_on.text
    assert plan_on.ledger.total_budget == tight_budget


# ---------------------------------------------------------------------------
# 6. D2_H2 Native Scoring & Bit-Exact Parity (Runs when torch is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_torch_available(), reason="torch not installed in this Python environment")
def test_d2_h2_scorer_auto_vs_explicit_and_optional_ref_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    reset_d2_h2_scorer_cache()
    assert is_r5_d2_available()

    ev_map, q_vec, now = _make_evidence_map(n=24, dim=1024)
    query = "What is the Atlas Q2 budget plan and Orion migration deadline?"
    scorer = D2H2Scorer()
    assert scorer.variant == "D2_H2"
    assert scorer.width == 205
    assert scorer.weight == D2_H2_SHA256

    # Build explicit (old_pool, new_pool) pair
    with steno_35_mode_override(
        {
            ENV_GA_ENABLED: "0",
            ENV_RC2_ENABLED: "0",
            ENV_FRONTIER_ENABLED: "0",
            ENV_P0B1_ENABLED: "0",
            ENV_FIX4_LEX_GRAPH: "0",
            ENV_MV_SEG_BOOST: "0",
            ENV_MV_SIDECAR_PATH: "",
        }
    ):
        snap_old, eff_q_old, now_str_old, _ = v12_bridge._get_or_build_v12_snapshot(ev_map, now=now, q_vec=q_vec)
        mp_old = snap_old.mp_index.retrieve(query, eff_q_old, now_str_old, cfg=MultiPathConfig.for_pool(120))

    with steno_35_mode_override(
        {
            ENV_RC2_ENABLED: "1",
            ENV_FIX4_LEX_GRAPH: "",
            ENV_FRONTIER_RECENCY_K: "2",
            ENV_MV_SEG_BOOST: "0",
            ENV_MV_SIDECAR_PATH: "",
        }
    ):
        snap_new, eff_q_new, now_str_new, _ = v12_bridge._get_or_build_v12_snapshot(ev_map, now=now, q_vec=q_vec)
        mp_new = snap_new.mp_index.retrieve(
            query, eff_q_new, now_str_new, cfg=MultiPathConfig.for_pool(120), intent_hints=(), mv_seg_boost=False
        )

    trace_explicit: dict = {}
    scores_explicit = scorer.score_evidence_map(
        evidence_map=ev_map,
        query=query,
        q_vec=q_vec,
        now=now,
        old_pool=(snap_old, mp_old),
        new_pool=(snap_new, mp_new),
        top_k=18,
        correction_protect=True,
        trace=trace_explicit,
    )
    trace_auto: dict = {}
    scores_auto = scorer.score_evidence_map(
        evidence_map=ev_map,
        query=query,
        q_vec=q_vec,
        now=now,
        top_k=18,
        correction_protect=True,
        trace=trace_auto,
    )

    assert len(scores_explicit) == len(ev_map)
    assert set(scores_explicit.keys()) == set(scores_auto.keys())
    raw_explicit = np.asarray(trace_explicit["raw"], dtype=np.float64)
    raw_auto = np.asarray(trace_auto["raw"], dtype=np.float64)
    assert np.isfinite(raw_explicit).all()
    assert float(np.max(np.abs(raw_explicit - raw_auto))) < 1e-6
    for k in scores_explicit:
        assert abs(scores_explicit[k] - scores_auto[k]) < 1e-6

    # Optional live parity check against sealed reference scorer when provided via env vars
    ref_dir_env = os.environ.get("STENO_35_PARITY_REF_DIR", "").strip()
    rt_dir_env = os.environ.get("STENO_35_PARITY_RUNTIME_DIR", "").strip()
    if ref_dir_env and rt_dir_env:
        ref_dir = Path(ref_dir_env)
        rt_dir = Path(rt_dir_env)
        if (ref_dir / "d2_scorer.py").is_file() and (rt_dir / "rc2_rank.py").is_file():
            sys.path.insert(0, str(rt_dir))
            try:
                spec_rc2 = importlib.util.spec_from_file_location("_ref_rc2_rank", rt_dir / "rc2_rank.py")
                mod_rc2 = importlib.util.module_from_spec(spec_rc2)
                spec_rc2.loader.exec_module(mod_rc2)

                spec_cons = importlib.util.spec_from_file_location("_ref_consumer", rt_dir / "consumer.py")
                mod_cons = importlib.util.module_from_spec(spec_cons)
                spec_cons.loader.exec_module(mod_cons)

                spec_d2 = importlib.util.spec_from_file_location("_ref_d2_scorer", ref_dir / "d2_scorer.py")
                mod_d2 = importlib.util.module_from_spec(spec_d2)
                spec_d2.loader.exec_module(mod_d2)

                ref_scorer = mod_d2.D2Scorer(rt_dir, ref_dir / "D2_H2.pt", mod_rc2, mod_cons)
                ref_trace: dict = {}
                ref_scores = ref_scorer.score_evidence_map(
                    evidence_map=ev_map,
                    query=query,
                    q_vec=q_vec,
                    now=now,
                    old_pool=(snap_old, mp_old),
                    new_pool=(snap_new, mp_new),
                    top_k=18,
                    correction_protect=True,
                    trace=ref_trace,
                )
                assert trace_explicit["pool_ids"] == ref_trace["pool_ids"]
                ref_raw = np.asarray(ref_trace["raw"], dtype=np.float64)
                max_diff = float(np.max(np.abs(raw_explicit - ref_raw)))
                assert max_diff < 1e-6, f"Parity drift vs reference D2Scorer: max_abs_diff={max_diff}"
                assert set(scores_explicit) == set(ref_scores)
                for k in ref_scores:
                    assert abs(scores_explicit[k] - ref_scores[k]) < 1e-6
            finally:
                if str(rt_dir) in sys.path:
                    sys.path.remove(str(rt_dir))


# ---------------------------------------------------------------------------
# 7. Unified STENO_35_GA_ENABLED=1 End-to-End Smoke Test + Fallback Verification
# ---------------------------------------------------------------------------


def test_unified_ga_end_to_end_smoke_and_default_341_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ga_env(monkeypatch)
    ev_map, q_vec, now = _make_evidence_map(n=24, dim=1024)
    query = "What is the Atlas Q2 budget plan?"
    assert latest_authorized_evidence_id(ev_map) == "c24"

    # 1. Default mode (env unset): uses frozen R4 GBDT, r5_d2_active absent
    scores_341, meta_341 = score_evidence_with_r4(
        evidence_map=ev_map,
        query=query,
        q_vec=q_vec,
        now=now,
        top_k=12,
    )
    assert meta_341["r4_reranker_active"] is True
    assert "r5_d2_active" not in meta_341
    assert len(scores_341) > 0

    rec_341 = run_reme_with_steno_v3(
        query=query,
        evidence_map=ev_map,
        now=now,
        query_embedding=q_vec,
        external_rank_scores=scores_341,
    )
    assert rec_341.commit_ok
    assert rec_341.final_tokens <= 4500

    # 2. Unified GA mode (`STENO_35_GA_ENABLED=1`): RC2 + D2_H2 (if torch) + S123a_v2_pr
    monkeypatch.setenv(ENV_GA_ENABLED, "1")
    scores_ga, meta_ga = score_evidence_with_r4(
        evidence_map=ev_map,
        query=query,
        q_vec=q_vec,
        now=now,
        top_k=18,
    )
    assert meta_ga["r4_reranker_active"] is True
    assert len(scores_ga) == len(ev_map)
    if is_torch_available():
        assert meta_ga.get("r5_d2_active") is True
        assert meta_ga["r4_model_version"].startswith("rc2-D2_H2-")
    else:
        # Clean graceful fallback to R4 GBDT when torch is absent
        assert "r5_d2_active" not in meta_ga

    # Also verify DebiasedV12Scorer.score_evidence_map works cleanly under GA=1
    direct_scores = DebiasedV12Scorer(DEFAULT_R4_PROD_PATH).score_evidence_map(
        evidence_map=ev_map,
        query=query,
        q_vec=q_vec,
        now=now,
        top_k=18,
    )
    assert len(direct_scores) == len(ev_map)

    # Single-query and multi-query end-to-end Steno v3 runs under GA=1
    rec_ga = run_reme_with_steno_v3(
        query=query,
        evidence_map=ev_map,
        now=now,
        query_embedding=q_vec,
        external_rank_scores=scores_ga,
    )
    assert rec_ga.commit_ok
    assert rec_ga.final_tokens <= 4500
    assert "Atlas" in rec_ga.text

    rec_ga_mq = run_reme_multi_with_steno_v3(
        queries=[query, "Orion migration deadline"],
        original_query="Atlas Q2 budget and Orion migration deadline",
        evidence_map=ev_map,
        now=now,
        query_embeddings=[q_vec, q_vec],
        external_rank_scores_list=[scores_ga, scores_ga],
    )
    assert rec_ga_mq.commit_ok
    assert rec_ga_mq.final_tokens <= 4500
    assert "Atlas" in rec_ga_mq.text
    assert "Orion" in rec_ga_mq.text

    # Verify latest_authorized_dialogue_id ignores daily index records
    dummy_recs = [
        SimpleNamespace(record_id="t1", turn=1, timestamp="2025-03-01T10:00:00Z", is_daily_index=False),
        SimpleNamespace(record_id="t2", turn=2, timestamp="2025-03-02T10:00:00Z", is_daily_index=False),
        SimpleNamespace(record_id="d3", turn=99, timestamp="2025-03-09T10:00:00Z", is_daily_index=True),
    ]
    assert latest_authorized_dialogue_id(dummy_recs) == "t2"


# ---------------------------------------------------------------------------
# 9. N3 Security Gate: L0 Pre-Filtering & 300/301, 800/801 Revocation Invariance
# ---------------------------------------------------------------------------


def test_n3_score_query_warm_revoke_boundary_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """N3: Revoking turn N+1 in a reused parent index across 300/301 and 800/801 adaptive pool boundaries
    must produce byte-for-byte identical pool width and R4 scores as never having had turn N+1."""
    _clear_ga_env(monkeypatch)
    monkeypatch.setenv(ENV_RC2_ENABLED, "1")
    scorer = DebiasedV12Scorer(DEFAULT_R4_PROD_PATH)
    q_vec = _unit_vec(7701, 64)
    base_dt = datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc)
    query = "What is the Atlas Q2 budget plan?"

    for n in (300, 800):
        turns = []
        vecs = np.zeros((n + 1, 64), dtype=np.float32)
        for i in range(1, n + 2):
            dt = base_dt + timedelta(hours=i)
            v = _unit_vec(2000 + i, 64)
            if i % 11 == 0 or i == n + 1:
                v = (0.6 * q_vec + 0.4 * v).astype(np.float32)
                v /= np.linalg.norm(v)
            vecs[i - 1] = v
            turns.append(
                {
                    "tid": i,
                    "session": f"s{(i - 1) // 10 + 1}",
                    "timestamp": dt.isoformat(),
                    "user": f"Atlas budget update item {i} secret marker SEC{i:05d}.",
                    "assistant": f"Confirmed Atlas item {i} marker ASST{i:05d}.",
                }
            )
        now_str = (base_dt + timedelta(hours=n + 5)).isoformat()
        fresh = scorer.build_domain_index(turns[:-1], vecs[:n])
        reused = scorer.build_domain_index(turns, vecs[: n + 1])

        expected = scorer.score_query(
            mp_index=fresh, query=query, q_vec=q_vec, now_str=now_str, top_k=18
        )
        # Warm cache on N+1, then revoke the (N+1)-th turn in place
        _ = scorer.score_query(
            mp_index=reused, query=query, q_vec=q_vec, now_str=now_str, top_k=18
        )
        reused.turns[-1]["authorized"] = False
        actual = scorer.score_query(
            mp_index=reused, query=query, q_vec=q_vec, now_str=now_str, top_k=18
        )
        assert f"t{n + 1}" not in actual
        assert reused.mp_index.count_eligible(now_str) == n
        assert actual == expected


def test_n3_product_branch_revocation_and_live_auth_300_800_byte_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N3: In `_run_steno_v3_branch` (`search.py`) and `score_evidence_with_r4`, revoking item N+1 via
    `revoked_ids` or `live_auth_checker` at the 300/301 and 800/801 boundaries must yield:
      1) identical reranker scores (zero width/stat perturbation),
      2) byte-identical final rendered packet vs an evidence_map that never contained item N+1,
      3) preserved L0 audit record (`l0_rejected`) and zero leaked markers."""
    import asyncio
    from time import monotonic
    from reme.twinwake.search import _run_steno_v3_branch

    _clear_ga_env(monkeypatch)
    monkeypatch.setenv(ENV_GA_ENABLED, "1")
    query = "What is the Atlas Q2 budget plan?"

    async def _run_branch_once(ev_map, q_vec, now, *, revoked_ids=(), live_auth_checker=None):
        async def _embed(_q):
            return q_vec

        response = SimpleNamespace(metadata={}, answer="")
        step = SimpleNamespace(
            file_store=SimpleNamespace(_get_query_embedding=_embed, _mutation_generation=0),
            context=SimpleNamespace(response=response, revoked_ids=list(revoked_ids)),
            logger=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
        )
        settings = SimpleNamespace(visibility=None, live_auth_checker=live_auth_checker)
        await _run_steno_v3_branch(
            step=step,
            query=query,
            search_filter=None,
            limit=18,
            min_score=0.0,
            tool_context_id=None,
            settings=settings,
            now=now,
            evidence=ev_map,
            vector=[],
            keyword=[],
            fused=[],
            scored={},
            eligible=[],
            cap=18,
            candidate_ids=[],
            card=None,
            details=None,
            hybrid=False,
            daily_dir="daily",
            seen_ids=set(),
            request_id="n3_boundary_test",
            prepare_ms=0.0,
            total_start=monotonic(),
            snapshot_meta={"neighbor_ids": {}, "snapshot_cache_hit": False, "bm25_rebuilt": False},
        )
        return response

    def _run_sync(coro):
        async def _inline_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        orig_to_thread = asyncio.to_thread
        asyncio.to_thread = _inline_to_thread
        try:
            coro.send(None)
        except StopIteration as stop:
            return stop.value
        finally:
            asyncio.to_thread = orig_to_thread
        raise AssertionError("unexpected external await")

    for n in (300, 800):
        ev_full, q_vec, now = _make_evidence_map(n=n + 1, dim=1024 if is_torch_available() else 64)
        # Attach model_dump on chunks as expected by search.py
        for cid, ev in ev_full.items():
            ev.chunk.model_dump = lambda **kw: {"id": cid}
        revoked_key = f"c{n + 1}"
        # Inject unmistakable unique markers into the revoked item
        ev_full[revoked_key].body = f"Atlas Q2 secret marker REV_USER_{n + 1}"
        ev_full[revoked_key].source["utterances"] = [
            {"speaker": "user", "text": f"Atlas Q2 secret marker REV_USER_{n + 1}"},
            {"speaker": "assistant", "text": f"Confirmed REV_ASST_{n + 1}"},
        ]
        ev_clean = {k: v for k, v in ev_full.items() if k != revoked_key}

        # 1) Direct score_evidence_with_r4 invariance
        sc_clean, _ = score_evidence_with_r4(
            evidence_map=ev_clean, query=query, q_vec=q_vec, now=now, top_k=18
        )
        sc_flag, _ = score_evidence_with_r4(
            evidence_map=ev_full, query=query, q_vec=q_vec, now=now, top_k=18,
            revoked_ids=[revoked_key],
        )
        sc_live, _ = score_evidence_with_r4(
            evidence_map=ev_full, query=query, q_vec=q_vec, now=now, top_k=18,
            live_auth_checker=lambda cid, path, ver, rk=revoked_key: cid != rk,
        )
        assert revoked_key not in sc_flag and revoked_key not in sc_live
        assert sc_flag == sc_clean
        assert sc_live == sc_clean

        # 2) Full `_run_steno_v3_branch` byte-identical packet invariance
        res_clean = _run_sync(_run_branch_once(ev_clean, q_vec, now))
        res_flag = _run_sync(_run_branch_once(ev_full, q_vec, now, revoked_ids=[revoked_key]))
        res_live = _run_sync(
            _run_branch_once(
                ev_full,
                q_vec,
                now,
                live_auth_checker=lambda cid, path, ver, rk=revoked_key: cid != rk,
            )
        )
        assert res_flag.answer == res_clean.answer
        assert res_live.answer == res_clean.answer
        assert f"REV_USER_{n + 1}" not in res_flag.answer and f"REV_ASST_{n + 1}" not in res_flag.answer
        assert f"REV_USER_{n + 1}" not in res_live.answer and f"REV_ASST_{n + 1}" not in res_live.answer
        assert revoked_key in res_flag.metadata["runtime_trace"]["l0_rejected"]
        assert revoked_key in res_live.metadata["runtime_trace"]["l0_rejected"]
        assert res_flag.metadata["runtime_trace"]["l0_admitted"] == n
        assert res_live.metadata["runtime_trace"]["l0_admitted"] == n


# ---------------------------------------------------------------------------
# 10. N2 Shared Query Cache Bit-Exactness & N1 Monotonic Post-S2 Refill
# ---------------------------------------------------------------------------


def test_n2_query_feature_cache_bit_exact_equivalence() -> None:
    """N2: Cached `QueryFeatureCache` evaluation must be bit-identical to uncached evaluation."""
    if not is_torch_available():
        pytest.skip("torch not installed")
    ev_map, q_vec, now = _make_evidence_map(n=36, dim=1024)
    query = "What is the Atlas Q2 budget plan? Previously it was changed."
    d2 = D2H2Scorer()
    old_p, new_p = d2._build_dual_pools(ev_map, query, q_vec, now)

    tr_cached: dict = {}
    sc_cached = d2.score_evidence_map(
        evidence_map=ev_map, query=query, q_vec=q_vec, now=now,
        old_pool=old_p, new_pool=new_p, top_k=18, trace=tr_cached,
    )

    orig_extract = d2._extract_pool
    try:
        d2._extract_pool = lambda pair, em, q, qv, nw, wide, *, cache=None: orig_extract(
            pair, em, q, qv, nw, wide, cache=None
        )
        tr_uncached: dict = {}
        sc_uncached = d2.score_evidence_map(
            evidence_map=ev_map, query=query, q_vec=q_vec, now=now,
            old_pool=old_p, new_pool=new_p, top_k=18, trace=tr_uncached,
        )
    finally:
        d2._extract_pool = orig_extract

    diff = float(np.max(np.abs(np.asarray(tr_cached["raw"]) - np.asarray(tr_uncached["raw"]))))
    assert diff == 0.0
    assert sc_cached == sc_uncached


# ---------------------------------------------------------------------------
# 11. P0 Read-Side Regressions: Unsigned Note P2 Isolation & 4-Layer due_day
# ---------------------------------------------------------------------------


def test_p0_unsigned_direct_notes_never_reserve_p2_floor_end_to_end() -> None:
    """Unsigned `_note_body` direct notes (new/add/confirm/edit/cancel/replace) must NOT
    independently enter P2 or lock `p2_floor=600`, even with dense vec > 0 and CJK unigram overlap."""
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    raw_records: list[dict] = [
        {
            "id": "t1",
            "path": "session/dialog/s1.jsonl",
            "start_line": 1,
            "end_line": 1,
            "session": "s1",
            "turn": 1,
            "timestamp": "2026-04-10T10:00:00+00:00",
            "known_at": "2026-04-10T10:00:00+00:00",
            "user": "我上个月买的那台富士相机是 X-T5 银色机身。",
            "assistant": "好的，已记录你买的是富士 X-T5 银色机身。",
            "text": "我上个月买的那台富士相机是 X-T5 银色机身。",
        },
        {
            "id": "t2",
            "path": "session/dialog/s1.jsonl",
            "start_line": 2,
            "end_line": 2,
            "session": "s1",
            "turn": 2,
            "timestamp": "2026-04-12T10:00:00+00:00",
            "known_at": "2026-04-12T10:00:00+00:00",
            "user": "顺便配了一颗 35mm f/1.4 定焦镜头。",
            "assistant": "收到，搭配 35mm f/1.4 镜头。",
            "text": "顺便配了一颗 35mm f/1.4 定焦镜头。",
        },
    ]

    # Inject a realistic mix of unsigned `reme/direct` notes across ALL ops (including edit/cancel/replace
    # and _EVENT_UPDATE_RE keywords like "记住/改为/取消/以后都", plus common CJK chars "我/的/了").
    ops_cycle = ("new", "add", "confirm", "edit", "replace", "cancel")
    vec_scores: dict[str, float] = {"t1": 0.92, "t2": 0.85}
    for i in range(1, 37):
        op = ops_cycle[(i - 1) % len(ops_cycle)]
        nid = f"note_{i}"
        sup = [f"digest/prev_{i}.md"] if op in ("edit", "replace", "cancel") else []
        raw_records.append(
            {
                "id": nid,
                "path": f"digest/note_{i}.md",
                "start_line": 1,
                "end_line": 1,
                "session": "s9",
                "turn": 2,
                "timestamp": f"2026-04-{(i % 15) + 1:02d}T09:00:00+00:00",
                "known_at": f"2026-04-{(i % 15) + 1:02d}T09:00:00+00:00",
                "user": "",
                "assistant": "",
                "text": f"日常杂项{i}：我记住以后都要改为每天喝温水，之前的咖啡习惯取消了。",
                "supersedes_ids": sup,
                "five4_op": op,
                "five4_item": f"杂项{i}",
                "five4_target": sup[0] if sup else "",
                "extra": {
                    "_note_body": True,
                    "five4_op": op,
                    "five4_item": f"杂项{i}",
                    "five4_target": sup[0] if sup else "",
                    "status": "active",
                    "source_turn": 2,
                },
            }
        )
        # Positive dense similarity (just like real 0.6B embeddings) to verify vec > 0 does not leak P2
        vec_scores[nid] = 0.52

    ext_scores = {"t1": 5.0, "t2": 4.2}
    pipe = StenoV3Pipeline(profile=PipelineProfile(max_primary=12, dynamic_primary_k=False, total_budget=4500))
    # 1) Ordinary (non-temporal) query containing common CJK unigrams ("我/的/了"):
    #    ZERO unsigned notes enter P2 verbatim or P2 events, and p2_floor_requested == 0.
    receipt = pipe.run(
        query="我买的那台相机是什么型号？",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert receipt.plan.p2_verbatim == ()
    assert receipt.plan.p2_events == ()
    assert receipt.plan.ledger.p2_floor_requested == 0
    assert "X-T5" in receipt.text
    assert "【相关原文】" not in receipt.text
    assert "【关键状态与事件演进】" not in receipt.text

    # 2) Temporal query ("之前"): unsigned notes STILL must not enter temporal P2 events in mixed corpora.
    receipt_temp = pipe.run(
        query="我之前买的那台相机是什么型号？",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert receipt_temp.commit_ok and not receipt_temp.commit_reject_reason
    assert receipt_temp.plan.p2_verbatim == ()
    assert all(not it.span.root_id.startswith("note_") for it in receipt_temp.plan.p2_events)


def test_p0_anchored_edit_note_pulled_with_primary_while_unanchored_blocked() -> None:
    """An unsigned `op=edit` note superseding a selected P1 primary MUST still be pulled into
    `p1_anchored`, while an unanchored `op=edit` note MUST be dropped without locking `p2_floor`."""
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    raw_records = [
        {
            "id": "old_hotel",
            "path": "digest/hotel_v1.md",
            "start_line": 1,
            "end_line": 1,
            "session": "s1",
            "turn": 1,
            "timestamp": "2026-04-10T10:00:00+00:00",
            "known_at": "2026-04-10T10:00:00+00:00",
            "user": "",
            "assistant": "",
            "text": "京都住宿预订了四条河原町酒店。",
            "extra": {"_note_body": True, "five4_op": "new", "five4_item": "京都住宿", "status": "active"},
        },
        {
            "id": "new_hotel",
            "path": "digest/hotel_v2.md",
            "start_line": 1,
            "end_line": 1,
            "session": "s2",
            "turn": 5,
            "timestamp": "2026-04-15T10:00:00+00:00",
            "known_at": "2026-04-15T10:00:00+00:00",
            "user": "",
            "assistant": "",
            "text": "最终换成岚山温泉旅馆。",
            "supersedes_ids": ["digest/hotel_v1.md"],
            "five4_op": "edit",
            "five4_target": "digest/hotel_v1.md",
            "extra": {
                "_note_body": True,
                "five4_op": "edit",
                "five4_item": "京都住宿",
                "five4_target": "digest/hotel_v1.md",
                "status": "active",
            },
        },
        {
            "id": "unrelated_edit",
            "path": "digest/other_v2.md",
            "start_line": 1,
            "end_line": 1,
            "session": "s3",
            "turn": 6,
            "timestamp": "2026-04-16T10:00:00+00:00",
            "known_at": "2026-04-16T10:00:00+00:00",
            "user": "",
            "assistant": "",
            "text": "我改了健身房会员卡到城西分店。",
            "supersedes_ids": ["digest/other_v1.md"],
            "five4_op": "edit",
            "five4_target": "digest/other_v1.md",
            "extra": {
                "_note_body": True,
                "five4_op": "edit",
                "five4_item": "健身房",
                "five4_target": "digest/other_v1.md",
                "status": "active",
            },
        },
    ]
    # Only `old_hotel` is scored by external ranker; `new_hotel` has zero lexical overlap with query "京都住宿".
    # Test both default supersedes-monotone promotion (new_hotel enters P1 primary) AND non-monotone
    # anchoring (old_hotel stays P1 primary while new_hotel is pulled into p1_anchored).
    ext_scores = {"old_hotel": 8.0}
    vec_scores = {"old_hotel": 0.90, "new_hotel": 0.10, "unrelated_edit": 0.35}

    pipe_monotone = StenoV3Pipeline(profile=PipelineProfile(max_primary=1, dynamic_primary_k=False, total_budget=4500))
    r_mono = pipe_monotone.run(
        query="我的京都住宿定在哪儿？",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert r_mono.commit_ok
    assert "new_hotel" in {it.span.root_id for it in (*r_mono.plan.p1_primary, *r_mono.plan.p1_anchored)}
    assert "岚山温泉旅馆" in r_mono.text
    assert r_mono.plan.p2_verbatim == ()
    assert r_mono.plan.p2_events == ()
    assert r_mono.plan.ledger.p2_floor_requested == 0
    assert "健身房" not in r_mono.text

    pipe_anchored = StenoV3Pipeline(
        profile=PipelineProfile(
            max_primary=1,
            dynamic_primary_k=False,
            enable_position_unbiased_rank=False,
            total_budget=4500,
        )
    )
    receipt = pipe_anchored.run(
        query="我的京都住宿定在哪儿？",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert receipt.commit_ok
    assert {it.span.root_id for it in receipt.plan.p1_primary} == {"old_hotel"}
    assert "new_hotel" in {it.span.root_id for it in receipt.plan.p1_anchored}
    assert "岚山温泉旅馆" in receipt.text
    assert receipt.plan.p2_verbatim == ()
    assert receipt.plan.p2_events == ()
    assert receipt.plan.ledger.p2_floor_requested == 0
    assert receipt.trace.l2_dropped.get("v54:unrelated_edit") == "unanchored_note_only"
    assert "健身房" not in receipt.text


def test_p0_due_day_four_layer_fixes() -> None:
    """Regression coverage for all 4 layers of `due_day` fixes in `DueTimeIndex`."""
    from reme.twinwake.steno_v3.due_time_index import DueTimeIndex, apply_due_time_boost

    day = datetime.fromisoformat("2026-04-20T12:00:00+08:00")

    # 1. Path-based explicit invalidation (`_path_to_rids`): supersedes_ids references path, not record_id
    idx_path = DueTimeIndex()
    idx_path.ingest_records(
        [
            {
                "id": "note_rent_1",
                "path": "digest/rent_v1.md",
                "turn": 1,
                "timestamp": "2026-04-19T10:00:00+08:00",
                "text": "提醒我明天交房租。",
            },
            {
                "id": "note_rent_cancel",
                "path": "digest/rent_v2.md",
                "turn": 2,
                "timestamp": "2026-04-19T15:00:00+08:00",
                "text": "变更记录",
                "five4_op": "cancel",
                "supersedes_ids": ["digest/rent_v1.md"],
            },
        ]
    )
    assert "note_rent_1" in idx_path.invalidated_ids
    assert idx_path.query(day) == []

    # 2. `op="edit"` with explicit unrelated target and NO cancel/reschedule cue must NOT implicitly kill
    idx_edit = DueTimeIndex()
    idx_edit.ingest_records(
        [
            {
                "id": "t_dental",
                "path": "session/s1.jsonl",
                "session_id": "s1",
                "turn": 1,
                "timestamp": "2026-04-19T09:00:00+08:00",
                "user": "提醒我明天去瑞尔医院复查牙科。",
            },
            {
                "id": "note_edit_other",
                "path": "digest/edit_other.md",
                "session_id": "s1",
                "turn": 2,
                "timestamp": "2026-04-19T14:00:00+08:00",
                "text": "瑞尔医院复查牙科的交通路线补充：地铁二号线直达。",
                "five4_op": "edit",
                "supersedes_ids": ["digest/route_v1.md"],
            },
        ]
    )
    assert "t_dental" not in idx_edit.invalidated_ids
    assert [e.record_id for e, _ in idx_edit.query(day)] == ["t_dental"]

    # 3. Long multi-sentence turn: cancel cue in Sentence 2 must NOT use Sentence 1 tokens to kill another reminder
    idx_sent = DueTimeIndex()
    idx_sent.ingest_records(
        [
            {
                "id": "t_rent",
                "session_id": "s1",
                "turn": 1,
                "timestamp": "2026-04-19T08:00:00+08:00",
                "user": "提醒我明天交房租给张房东。",
            },
            {
                "id": "t_mixed",
                "session_id": "s1",
                "turn": 2,
                "timestamp": "2026-04-19T16:00:00+08:00",
                "user": "刚才跟张房东聊了交房租的细节。另外上周的宽带维修预约已经取消了。",
            },
        ]
    )
    assert "t_rent" not in idx_sent.invalidated_ids
    assert [e.record_id for e, _ in idx_sent.query(day)] == ["t_rent"]

    # 4. Same-turn verbatim + derived note dedup (preferring verbatim) + pre-topK `exclude_ids` backfill
    idx_dedup = DueTimeIndex()
    idx_dedup.ingest_records(
        [
            {
                "id": "t10",
                "session_id": "s1",
                "turn": 10,
                "timestamp": "2026-04-19T09:00:00+08:00",
                "user": "提醒我明天上午提交季度报告。",
            },
            {
                "id": "n10",
                "session_id": "s1",
                "turn": 10,
                "source_turn": 10,
                "timestamp": "2026-04-19T09:00:00+08:00",
                "text": "提醒我明天上午提交季度报告。",
            },
            {
                "id": "t20",
                "session_id": "s1",
                "turn": 20,
                "timestamp": "2026-04-19T10:00:00+08:00",
                "user": "提醒我明天下午去银行续签。",
            },
            {
                "id": "t30",
                "session_id": "s1",
                "turn": 30,
                "timestamp": "2026-04-19T11:00:00+08:00",
                "user": "提醒我明天晚上接机。",
            },
            {
                "id": "t40",
                "session_id": "s1",
                "turn": 40,
                "timestamp": "2026-04-19T12:00:00+08:00",
                "user": "提醒我明天给妈妈打电话。",
            },
        ]
    )
    # Without exclusion: t10+n10 dedup to 1 slot (verbatim t10 wins over n10) -> top-3 are 3 distinct turns
    top3_ids = [e.record_id for e, _ in idx_dedup.query(day, top_k=3)]
    assert len(top3_ids) == 3
    assert "n10" not in top3_ids
    # With t20 excluded pre-topK: remaining 3 distinct active turns backfill cleanly
    _, clues = apply_due_time_boost(idx_dedup, "你好", day, {}, exclude_ids=frozenset({"t20"}))
    assert set(clues.keys()) == {"t10", "t30", "t40"}


def test_p0_verbatim_cap_preserves_date_clue_and_l3_renders_p1_due_clue() -> None:
    """`build_verbatim_channel[:28]` must preserve `date_clue_text` items ahead of >28 updates,
    and `l3_arbiter` must surface P1 due clues into `【今日事项线索】` without altering `[user @ ts]`."""
    from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
    from reme.twinwake.steno_v3.l1_channels import build_verbatim_channel

    now = datetime.fromisoformat("2026-04-20T12:00:00+08:00")
    raw_records: list[dict] = []
    # 35 spoken update turns matching the query strongly (> 28 cap)
    for i in range(1, 36):
        raw_records.append(
            {
                "id": f"upd_{i}",
                "path": "session/dialog/s1.jsonl",
                "start_line": i,
                "end_line": i,
                "session": "s1",
                "turn": i,
                "timestamp": f"2026-04-{(i % 15) + 1:02d}T10:00:00+08:00",
                "known_at": f"2026-04-{(i % 15) + 1:02d}T10:00:00+08:00",
                "user": f"项目气象站更新第{i}条：今日天气预报模块配置已调整。",
                "assistant": f"已记录第{i}条天气预报模块更新。",
                "five4_op": "update",
                "five4_item": f"气象站{i}",
            }
        )
    # 1 due reminder with ZERO lexical overlap with query "今日天气预报"
    due_user_text = "提醒我明天提交季度审计材料。"
    raw_records.append(
        {
            "id": "t_due",
            "path": "session/dialog/s2.jsonl",
            "start_line": 1,
            "end_line": 1,
            "session": "s2",
            "turn": 40,
            "timestamp": "2026-04-19T11:00:00+08:00",
            "known_at": "2026-04-19T11:00:00+08:00",
            "user": due_user_text,
            "assistant": "好的，明天提醒你提交季度审计材料。",
        }
    )

    # 1) Direct L1 check: [:28] truncation preserves `t_due`'s date_clue_text despite >28 higher-BM25 updates
    view = build_authorized_view(query="今日天气预报", raw_records=raw_records, now=now)
    v_items = build_verbatim_channel(view)
    assert len(v_items) == 28
    assert any(it.span.root_id == "t_due" and it.date_clue_text for it in v_items)

    # 2) Full pipeline with DueRequest: P1 delivers verbatim `t_due` AND renders 【今日事项线索】
    due_req = DueRequest(DueSnapshotCache(), now, "daily")
    ext_scores = {f"upd_{i}": 5.0 - 0.05 * i for i in range(1, 20)}
    pipe = StenoV3Pipeline(profile=PipelineProfile(max_primary=12, total_budget=4500), due_request=due_req)
    receipt = pipe.run(
        query="今日天气预报",
        raw_records=raw_records,
        now=now,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert "t_due" in due_req.hits
    assert any(it.span.root_id == "t_due" for it in receipt.plan.p1_primary)
    assert f"[user @ 2026-04-19T11:00:00+08:00] {due_user_text}" in receipt.text
    assert "【今日事项线索】" in receipt.text
    clue_sec = receipt.text.split("【今日事项线索】", 1)[1].split("【作答契约】", 1)[0]
    assert "提交季度审计材料" in clue_sec


# ---------------------------------------------------------------------------
# 12. Universal Packing Priority (dynamic_primary_k=True + p3_neighbors Fair Share)
# ---------------------------------------------------------------------------


def test_universal_pack_priority_neighbors_not_starved_under_dynamic_primary_k() -> None:
    """With `dynamic_primary_k=True` and physical neighbors present:
      1) Core P1 (`#1..max_primary`) packs first;
      2) Priority continuous physical neighbors (`p3_neighbors`, including any sitting in `#max_primary+1..48`)
         are admitted in Phase 3A BEFORE the dynamic-K tail (`#max_primary+1..48`);
      3) Remaining slack after Phase 3A STILL admits dynamic-K tail items into `p1_primary`
         (neither neighbors nor expanded tail starves the other);
      4) Zero duplicate roots across `p1_primary` & `p3_neighbors`, and final tokens <= hard budget."""
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    # Build 60 consecutive turns (~75 tok each) on one continuous session path
    raw_records: list[dict] = []
    for i in range(1, 61):
        ts = (datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc) + timedelta(hours=i * 4)).isoformat()
        u_txt = (
            f"第{i}轮工作沟通记录：关于北极星模块第{i}号子任务的参数、接口字段与联调进度确认。"
        )
        a_txt = (
            f"收到，已记录北极星第{i}号子任务联调参数与负责人说明，后续按节点跟进。"
        )
        raw_records.append(
            {
                "id": f"t{i}",
                "path": "session/dialog/continuous.jsonl",
                "start_line": i,
                "end_line": i,
                "session": "s1",
                "turn": i,
                "timestamp": ts,
                "known_at": ts,
                "user": u_txt,
                "assistant": a_txt,
                "text": u_txt,
            }
        )

    # Physical ±2 neighbors over all 60 continuous turns
    neighbor_ids: dict[str, tuple[str, ...]] = {}
    for i in range(1, 61):
        nbrs = tuple(f"t{j}" for j in (i - 2, i - 1, i + 1, i + 2) if 1 <= j <= 60)
        neighbor_ids[f"t{i}"] = nbrs

    # Put 12 spaced core hits (t5, t10, t15, ..., t60? use t5,t10,...,t55 + t2 -> 12 seeds whose ±1 neighbors
    # are NOT in core Top-12). Give the remaining 48 turns lower scores so dynamic_primary_k=True expands
    # eff_top_k to 48, INCLUDING e.g. t6 (neighbor of rank-1 seed t5) at rank ~#35!
    core_seeds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 58]
    core_set = set(core_seeds)
    ext_scores: dict[str, float] = {}
    vec_scores: dict[str, float] = {}
    for rank_idx, tid in enumerate(core_seeds):
        ext_scores[f"t{tid}"] = 100.0 - rank_idx * 1.0
        vec_scores[f"t{tid}"] = 0.95 - rank_idx * 0.01

    tail_tids = [i for i in range(1, 61) if i not in core_set]
    # Place t6 (immediate +1 neighbor of #1 seed t5) deliberately deep in the expanded tail (#35)
    tail_tids.remove(6)
    tail_tids.insert(22, 6)
    for pos, tid in enumerate(tail_tids):
        ext_scores[f"t{tid}"] = 50.0 - pos * 0.5
        vec_scores[f"t{tid}"] = 0.30 - pos * 0.002

    # Choose a tight budget (~2,800 tok) where Top-12 core (~950 tok) leaves ~1,850 tok:
    # previously dynamic_primary_k=True packed #13..#48 first and starved p3_neighbors to 0!
    profile = PipelineProfile(
        name="universal_pack_priority_test",
        total_budget=2800,
        supplement_floor=0,
        max_primary=12,
        max_primary_cap=48,
        dynamic_primary_k=True,
        dedup_alpha=0.0,
        enable_compression_proposals=False,
        neighbor_seed_limit=6,
        neighbor_ids=neighbor_ids,
    )
    pipe = StenoV3Pipeline(profile=profile)
    receipt = pipe.run(
        query="北极星模块联调进度",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=(),
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert receipt.final_tokens <= 2800
    assert count_tokens(receipt.text) == receipt.final_tokens

    p1_roots = [it.span.root_id for it in receipt.plan.p1_primary]
    nbr_roots = [it.span.root_id for it in receipt.plan.p3_neighbors]

    # 1) All 12 core seeds packed in p1_primary
    for tid in core_seeds:
        assert f"t{tid}" in p1_roots[:12]

    # 2) Physical neighbors are NOT starved (at least 3-6 neighbors packed, including deep-tail neighbor t6!)
    assert len(nbr_roots) >= 3
    assert "t6" in nbr_roots or "t4" in nbr_roots

    # 3) Remaining budget after Phase 3A STILL packs expanded tail items into p1_primary!
    assert len(p1_roots) > 12

    # 4) Zero duplicate roots across p1_primary and p3_neighbors
    assert set(p1_roots).isdisjoint(set(nbr_roots))


def test_universal_pack_priority_no_neighbors_expands_to_cap48_and_respects_4500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without neighbor candidates (flat single-span corpora):
      1) Short-utterance corpus with `dynamic_primary_k=True` still expands up to `max_primary_cap=48`;
      2) `S1_v2` post-refill `last-1` floor remains intact;
      3) Strictly <= 4,500 cl100k_base tokens."""
    _clear_ga_env(monkeypatch)
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)

    raw_records: list[dict] = []
    ext_scores: dict[str, float] = {}
    vec_scores: dict[str, float] = {}
    for i in range(1, 55):
        ts = (datetime(2026, 2, 1, 8, 0, tzinfo=timezone.utc) + timedelta(hours=i * 6)).isoformat()
        u_txt = f"Short note {i}: alpha metric value {i}."
        a_txt = f"Ack {i}."
        raw_records.append(
            {
                "id": f"s{i}",
                "path": "session/s1.jsonl",
                "start_line": i,
                "end_line": i,
                "session": "s1",
                "turn": i,
                "timestamp": ts,
                "known_at": ts,
                "user": u_txt,
                "assistant": a_txt,
                "text": u_txt,
            }
        )
        # Make the latest turn s54 rank last so S1_v2 must recover it into the packet
        ext_scores[f"s{i}"] = -10.0 if i == 54 else (100.0 - i)
        vec_scores[f"s{i}"] = 0.50

    profile = PipelineProfile(
        total_budget=4500,
        max_primary=12,
        max_primary_cap=48,
        dynamic_primary_k=True,
        dedup_alpha=0.0,
    )
    receipt = StenoV3Pipeline(profile=profile).run(
        query="alpha metric value",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=(),
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert receipt.final_tokens <= 4500
    assert count_tokens(receipt.text) == receipt.final_tokens
    assert receipt.plan.p3_neighbors == ()
    # Dynamic-K expanded to full cap=48 (plus S1_v2 slack-appended s54 -> 49 total)
    assert len(receipt.plan.p1_primary) >= 48
    assert "s54" in {it.span.root_id for it in receipt.plan.p1_primary}


def test_step_a_rc1_postpack_runs_before_s1_v2_and_reverts_cross_day_ts_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step A ordering & L1B safety invariants:
      1) `apply_rc1_postpack` runs strictly BEFORE `apply_s1_v2_post_refill`, so `S1_v2`'s
         `last-1` does NOT prematurely advance `rc1_postpack`'s frontier `cutoff` and block
         strictly-later updates outside `native_r4`;
      2) When `rc1_postpack` leaves non-empty same-day `ts_overrides` and `S1_v2` then inserts
         a cross-day `last-1`, `apply_s1_v2_post_refill` clears unsafe `ts_overrides` so L1B
         bijective decoding can never be corrupted."""
    from dataclasses import replace as dc_replace
    import reme.twinwake.steno_v3.balanced_refill as br_mod
    import reme.twinwake.steno_v3.rc1_postpack as rc1_mod
    from reme.twinwake.steno_v3.l4_renderer import DisplayOverrides, commit_and_render

    _clear_ga_env(monkeypatch)
    monkeypatch.setenv(ENV_DOWNSTREAM_V2, "1")
    monkeypatch.setenv("STENO_34_ENABLED", "1")
    monkeypatch.setenv("STENO_34_L1_MODE", "bijective")

    call_order: list[str] = []
    orig_rc1 = rc1_mod.apply_rc1_postpack
    orig_s1_v2 = br_mod.apply_s1_v2_post_refill

    def _wrapped_rc1(*args, **kwargs):
        call_order.append("rc1_postpack")
        return orig_rc1(*args, **kwargs)

    def _wrapped_s1_v2(*args, **kwargs):
        call_order.append("s1_v2")
        return orig_s1_v2(*args, **kwargs)

    monkeypatch.setattr(rc1_mod, "apply_rc1_postpack", _wrapped_rc1)
    monkeypatch.setattr(br_mod, "apply_s1_v2_post_refill", _wrapped_s1_v2)

    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    raw_records: list[dict] = []
    ext_scores: dict[str, float] = {}
    vec_scores: dict[str, float] = {}

    # 16 same-day records (2026-04-10 09:00..11:30 +08:00), ranked in native_r4
    for i in range(1, 17):
        hh = 9 + (i * 10) // 60
        mm = (i * 10) % 60
        ts = f"2026-04-10T{hh:02d}:{mm:02d}:00+08:00"
        u_txt = f"Project breeze sync {i}: module interface spec and checklist item {i}."
        a_txt = f"Noted breeze item {i}."
        raw_records.append(
            {
                "id": f"d{i}",
                "path": "session/s1.jsonl",
                "start_line": i,
                "end_line": i,
                "session": "s1",
                "turn": i,
                "timestamp": ts,
                "known_at": ts,
                "user": u_txt,
                "assistant": a_txt,
                "text": u_txt,
            }
        )
        ext_scores[f"d{i}"] = 100.0 - i
        vec_scores[f"d{i}"] = 0.65

    # Strictly-later same-day record OUTSIDE native_r4 (2026-04-10 15:00 +08:00):
    # No event-channel date/action cues, so rc1_postpack's strictly-later frontier is the sole
    # path that admits d_update into p1_primary. If S1_v2 ran before rc1_postpack, d_last
    # (2026-04-15) would pin cutoff to 2026-04-15 and block d_update!
    ts_upd = "2026-04-10T15:00:00+08:00"
    u_upd = "Project breeze sync summary: module interface spec and checklist addendum."
    raw_records.append(
        {
            "id": "d_update",
            "path": "session/s1.jsonl",
            "start_line": 17,
            "end_line": 17,
            "session": "s1",
            "turn": 17,
            "timestamp": ts_upd,
            "known_at": ts_upd,
            "user": u_upd,
            "assistant": "Recorded breeze addendum.",
            "text": u_upd,
        }
    )
    vec_scores["d_update"] = 0.85

    # Cross-day latest turn IN native_r4 with very low rank so L2 drops it past max_primary_cap
    # (cap=14 < 16 same-day items) and S1_v2 must recover it after rc1_postpack.
    ts_last = "2026-04-15T10:30:00+08:00"
    u_last = "Cross-day unrelated note: restock pantry coffee beans."
    raw_records.append(
        {
            "id": "d_last",
            "path": "session/s1.jsonl",
            "start_line": 18,
            "end_line": 18,
            "session": "s1",
            "turn": 18,
            "timestamp": ts_last,
            "known_at": ts_last,
            "user": u_last,
            "assistant": "Okay.",
            "text": u_last,
        }
    )
    ext_scores["d_last"] = -50.0
    vec_scores["d_last"] = 0.10

    profile = PipelineProfile(
        total_budget=4500,
        max_primary=10,
        max_primary_cap=14,
        dynamic_primary_k=True,
        dedup_alpha=0.0,
    )
    pipe = StenoV3Pipeline(profile=profile)
    receipt = pipe.run(
        query="Project breeze module interface spec checklist",
        raw_records=raw_records,
        now=now,
        precomputed_vec_scores=vec_scores,
        external_rank_scores=ext_scores,
        r4_ids=ext_scores.keys(),
    )
    assert receipt.commit_ok and not receipt.commit_reject_reason
    assert receipt.final_tokens <= 4500
    assert call_order == ["rc1_postpack", "s1_v2"]
    assert not any(it.span.root_id == "d_update" for it in receipt.plan.p2_events)
    packed_roots = {it.span.root_id for it in receipt.plan.p1_primary}
    # Both rc1_postpack's strictly-later update AND S1_v2's cross-day last-1 are delivered!
    assert "d_update" in packed_roots
    assert "d_last" in packed_roots

    # Counterfactual check: if d_last (2026-04-15) had already been inserted before rc1_postpack,
    # cutoff would be pinned at 2026-04-15 and rc1_postpack could NOT admit d_update (2026-04-10).
    from reme.twinwake.steno_v3.contracts import AdjudicationPlan
    from reme.twinwake.steno_v3.l0_auth import build_authorized_view

    view = build_authorized_view(
        raw_records=raw_records,
        query="Project breeze module interface spec checklist",
        now=now,
        profile=profile,
    )
    p1_without_update = tuple(it for it in receipt.plan.p1_primary if it.span.root_id != "d_update")
    premature_last_rec = commit_and_render(
        view,
        dc_replace(receipt.plan, p1_primary=p1_without_update),
        l1_counts=receipt.trace.l1_channel_counts,
        l2_primary_ids=receipt.trace.l2_primary_ids,
        l2_dropped=receipt.trace.l2_dropped,
        elapsed_ms=0.0,
    )
    blocked_rc1 = orig_rc1(view, premature_last_rec, vec_scores=vec_scores, native_r4=ext_scores)
    assert "d_update" not in {it.span.root_id for it in blocked_rc1.plan.p1_primary}

    # 2) Direct L1B cross-day ts_overrides safety check on apply_s1_v2_post_refill:
    # Build a same-day receipt carrying non-empty L1B ts_overrides, then insert cross-day d_last.
    same_day_p1 = tuple(it for it in receipt.plan.p1_primary if it.span.root_id != "d_last")
    last_item = next(it for it in receipt.plan.p1_primary if it.span.root_id == "d_last")
    ts_ovr = {
        it.item_id: f"{it.timestamp[:10]} {it.timestamp[11:16]}"
        for it in same_day_p1[1:]
        if it.timestamp
    }
    assert ts_ovr
    same_day_ovr = DisplayOverrides({}, frozenset(), ts_ovr)
    same_day_plan = dc_replace(receipt.plan, p1_primary=same_day_p1, text_overrides=same_day_ovr)

    base_same_day = commit_and_render(
        view,
        same_day_plan,
        l1_counts=receipt.trace.l1_channel_counts,
        l2_primary_ids=receipt.trace.l2_primary_ids,
        l2_dropped=receipt.trace.l2_dropped,
        elapsed_ms=0.0,
    )
    assert isinstance(base_same_day.plan.text_overrides, DisplayOverrides)
    assert base_same_day.plan.text_overrides.ts_overrides

    adj_cross = AdjudicationPlan(
        primary_items=(*same_day_p1, last_item),
        anchored_dependencies=(),
        supplement_candidates=(),
        refill_candidates=(),
        broad_active=False,
        event_suppressed_by_broad=False,
        dropped_reasons={},
        ranking_notes={"_s1_v2_last_item": last_item},
    )
    fixed = orig_s1_v2(view, base_same_day, adj_cross)
    assert fixed.commit_ok and not fixed.commit_reject_reason
    assert fixed.final_tokens <= profile.total_budget
    assert any(it.span.root_id == "d_last" for it in fixed.plan.p1_primary)
    # Cross-day last-1 insertion MUST clear unsafe same-day ts_overrides back to canonical ISO timestamps
    assert isinstance(fixed.plan.text_overrides, DisplayOverrides)
    assert fixed.plan.text_overrides.ts_overrides == {}
    assert f"[user @ {same_day_p1[1].timestamp}]" in fixed.text
