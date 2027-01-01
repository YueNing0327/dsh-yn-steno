"""Unit tests for Steno 3.5.4 Research Tracks R1, R2, and R3."""
from __future__ import annotations

from datetime import date, datetime, timezone
import os
import unittest
from unittest.mock import patch

import numpy as np

from reme.twinwake.nextgen_v12.unified_recall import (
    UnifiedEntityEventGraph2Hop,
    UnifiedRecallConfig,
    UnifiedRecallIndex,
)
from reme.twinwake.steno_v3.contracts import ChannelKind, EvidenceItem, SpanRef
from reme.twinwake.steno_v3.l4_renderer import (
    ANTI_FABRICATION_CONTRACT,
    ANTI_FABRICATION_CONTRACT_EN,
    count_tokens,
    render_draft,
)
from reme.twinwake.steno_v3.query_decomposer import decompose_complex_query


def _make_turn(i: int, sess: str, user: str, asst: str = "Noted.", *, day: int = 1, ev: str | None = None) -> dict:
    ts = f"2026-11-{day:02d}T10:{i % 60:02d}:00+00:00"
    d = {
        "id": str(i + 1),
        "turn": i + 1,
        "orig_turn": i + 1,
        "session": sess,
        "user": user,
        "assistant": asst,
        "time": ts,
        "spoken_at": ts,
        "known_at": ts,
        "authorized": True,
    }
    if ev is not None:
        d["ev"] = ev
        d["ot"] = [i + 1]
    return d


class TestSteno354ResearchR1R2R3(unittest.TestCase):
    def test_r1_query_decomposer_triggers_only_on_multi_item_and_caps_at_3(self) -> None:
        # Regular single-topic queries MUST NOT trigger (0% false positive).
        for simple_q in (
            "灯塔阅读会定在什么时候？",
            "What is my coffee preference?",
            "我上次提到的显卡型号是什么",
            "When is Dr. Lin's dentist appointment?",
        ):
            self.assertEqual(decompose_complex_query(simple_q), [simple_q], simple_q)

        # Explicit ZH comparison / respectively queries decompose cleanly (<= 3 total).
        zh_cmp = decompose_complex_query("对比一下方案A和方案B的预算差异")
        self.assertEqual(len(zh_cmp), 3)
        self.assertEqual(zh_cmp[0], "对比一下方案A和方案B的预算差异")

        zh_resp = decompose_complex_query("北京出差和上海峰会分别定在哪天？")
        self.assertEqual(len(zh_resp), 3)

        # Explicit EN comparison & temporal ordering queries decompose cleanly (<= 3 total).
        en_cmp = decompose_complex_query("Compare Project Apollo and Project Orion deadlines?")
        self.assertEqual(len(en_cmp), 3)
        self.assertIn("Project Apollo", en_cmp[1])
        self.assertIn("Project Orion", en_cmp[2])

        en_ord = decompose_complex_query("Which happened earlier, adopting Luna or moving to Kyoto?")
        self.assertEqual(len(en_ord), 3)

        # Numbered list of 4 events is strictly capped to original + 2 sub-queries (= 3).
        numbered = "Put these in chronological order:\n1. Bought RTX 4090\n2. Started Project Apollo\n3. Visited Kyoto\n4. Joined Book Club"
        out_num = decompose_complex_query(numbered)
        self.assertEqual(len(out_num), 3)

    def test_r2_l4_contract_v2_bilingual_switch_and_past_due_badge_and_default_off(self) -> None:
        en_item = EvidenceItem(
            item_id="e1",
            channel=ChannelKind.DIALOGUE,
            span=SpanRef(root_id="e1", path="session/s1.jsonl", start_line=1, end_line=1, source_version="v1"),
            text="User: Booked Project Apollo review on 2026-11-10.",
            user_text="Booked Project Apollo review on 2026-11-10.",
            timestamp="2026-11-01T10:00:00+00:00",
            known_at="2026-11-01T10:00:00+00:00",
            score=0.95,
            metadata={"due": {"d": "2026-11-10", "s": "active"}, "status_tag": "latest_update"},
        )

        # Default OFF (=0): exact Chinese contract & labels preserved (zero diff!).
        with patch.dict(os.environ, {"STENO_354_L4_CONTRACT_V2": "0"}):
            txt_off, _ = render_draft(
                p1_primary=[en_item], p1_anchored=[], p2_verbatim=[], p2_date_clues=[],
                p2_events=[], p2_broad=[], p3_neighbors=[], p3_recent=[],
                text_overrides={}, include_contract=True,
                query="Did Project Apollo review finish?", now_date=date(2026, 11, 20),
            )
            self.assertIn("【作答契约】", txt_off)
            self.assertIn("最新生效", txt_off)
            self.assertNotIn("past-due·unconfirmed", txt_off)

        # Opt-in ON (=1) on English query: English contract + English header + past-due badge, fewer tokens!
        with patch.dict(os.environ, {"STENO_354_L4_CONTRACT_V2": "1"}):
            txt_on, _ = render_draft(
                p1_primary=[en_item], p1_anchored=[], p2_verbatim=[], p2_date_clues=[],
                p2_events=[], p2_broad=[], p3_neighbors=[], p3_recent=[],
                text_overrides={}, include_contract=True,
                query="Did Project Apollo review finish?", now_date=date(2026, 11, 20),
            )
            self.assertIn("[Answer Contract]", txt_on)
            self.assertIn("[Relevant Memory]", txt_on)
            self.assertIn("LATEST", txt_on)
            self.assertIn("past-due·unconfirmed", txt_on)
            self.assertNotIn("【作答契约】", txt_on)
            self.assertLess(count_tokens(ANTI_FABRICATION_CONTRACT_EN), count_tokens(ANTI_FABRICATION_CONTRACT))

            # Chinese query keeps Chinese contract + Chinese past-due badge!
            zh_item = EvidenceItem(
                item_id="z1",
                channel=ChannelKind.DIALOGUE,
                span=SpanRef(root_id="z1", path="session/s1.jsonl", start_line=1, end_line=1, source_version="v1"),
                text="用户：定于2026-11-10去瑞尔齿科复诊。",
                user_text="定于2026-11-10去瑞尔齿科复诊。",
                timestamp="2026-11-01T10:00:00+00:00",
                known_at="2026-11-01T10:00:00+00:00",
                score=0.95,
                metadata={"due": {"d": "2026-11-10", "s": "active"}},
            )
            txt_zh, _ = render_draft(
                p1_primary=[zh_item], p1_anchored=[], p2_verbatim=[], p2_date_clues=[],
                p2_events=[], p2_broad=[], p3_neighbors=[], p3_recent=[],
                text_overrides={}, include_contract=True,
                query="瑞尔齿科复诊办完了吗？", now_date=date(2026, 11, 20),
            )
            self.assertIn("【作答契约】", txt_zh)
            self.assertIn("已过期·未见后续", txt_zh)

    def test_r3_incremental_prefix_reuse_exact_parity_with_full_rebuild(self) -> None:
        rng = np.random.default_rng(42)
        topics = [
            "Project Apollo launch with Dr. Lin at Starlight Hall",
            "Kyoto hotel reservation near Kamo River",
            "RTX 4090 benchmark on Qwen3-0.6B embeddings",
            "Lighthouse Reading Club meeting about Three Body",
            "Smile Clinic dental checkup rescheduled to Friday",
        ]
        n_total = 540
        turns = [
            _make_turn(
                i,
                f"sess_{i // 30}",
                f"{topics[i % len(topics)]} note #{i} ref CODE{i % 17:02d}",
                f"Confirmed details for {topics[i % len(topics)]}.",
                day=1 + (i // 30),
            )
            for i in range(n_total)
        ]
        vecs = rng.normal(size=(n_total, 32)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        q_vec = vecs[10].tolist()
        cfg = UnifiedRecallConfig.for_pool(120)

        # Index A builds incrementally at cutoff 490 -> 515 -> 540 (triggers Layer-3 prefix reuse!)
        idx_inc = UnifiedRecallIndex(turns, vecs)
        _ = idx_inc.retrieve("Project Apollo Dr. Lin", q_vec, "2026-11-25T00:00:00+00:00", cutoff_turn=490, cfg=cfg)
        _ = idx_inc.retrieve("Project Apollo Dr. Lin", q_vec, "2026-11-25T00:00:00+00:00", cutoff_turn=515, cfg=cfg)
        res_inc = idx_inc.retrieve("Project Apollo Dr. Lin", q_vec, "2026-11-25T00:00:00+00:00", cutoff_turn=540, cfg=cfg)
        self.assertGreaterEqual(idx_inc.get_cache_stats()["layer3_incremental_reuses"], 2)

        # Index B builds fresh from scratch at cutoff 540!
        idx_fresh = UnifiedRecallIndex(turns, vecs)
        res_fresh = idx_fresh.retrieve("Project Apollo Dr. Lin", q_vec, "2026-11-25T00:00:00+00:00", cutoff_turn=540, cfg=cfg)

        self.assertEqual(res_inc.turn_ids, res_fresh.turn_ids)
        self.assertEqual(dict(res_inc.track_counts), dict(res_fresh.track_counts))
        for c_inc, c_fr in zip(res_inc.candidates, res_fresh.candidates):
            self.assertEqual(c_inc.turn_id, c_fr.turn_id)
            self.assertEqual(c_inc.sources, c_fr.sources)
            self.assertEqual(c_inc.entry_source, c_fr.entry_source)
            for fk, fv in c_inc.features.items():
                self.assertAlmostEqual(fv, c_fr.features[fk], places=10, msg=f"feature {fk}")

    def test_r3_v12_bridge_unified_cache_prefix_reuse_and_invalidation(self) -> None:
        from types import SimpleNamespace as NS
        from reme.twinwake.nextgen_v12 import v12_bridge

        v12_bridge.clear_v12_snapshot_cache()
        rng = np.random.default_rng(7)
        now = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
        vecs = rng.normal(size=(520, 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        q_vec = vecs[5].tolist()

        def _make_ev(n_items: int, *, mutate_idx: int | None = None) -> dict:
            ev = {}
            for i in range(n_items):
                dt_i = datetime(2026, 11, 1 + (i // 30), 10, i % 60, tzinfo=timezone.utc)
                u_txt = f"Project Apollo turn {i} CODE{i % 13:02d}"
                if mutate_idx == i:
                    u_txt = f"MUTATED Project Orion turn {i}"
                src = {
                    "path": f"session/s{i // 30}.jsonl",
                    "session": f"s{i // 30}",
                    "turn": i + 1,
                    "start_line": i + 1,
                    "end_line": i + 1,
                    "utterances": [{"speaker": "user", "text": u_txt}, {"speaker": "assistant", "text": "Noted."}],
                }
                ev[f"t{i+1}"] = NS(source=src, chunk=NS(embedding=vecs[i], metadata={}), first_time=dt_i, last_time=dt_i, body=u_txt)
            return ev

        ev_500 = _make_ev(500)
        snap1, eff_q1, now_s1, hit1 = v12_bridge._get_or_build_unified_v12_snapshot(ev_500, now=now, q_vec=q_vec, cutoff_turn=500)
        self.assertFalse(hit1)
        _ = snap1.mp_index.retrieve("Project Apollo", eff_q1, now_s1, cutoff_turn=500)

        # Exact cache hit on identical evidence
        snap1b, _, _, hit1b = v12_bridge._get_or_build_unified_v12_snapshot(ev_500, now=now, q_vec=q_vec, cutoff_turn=500)
        self.assertTrue(hit1b)
        self.assertIs(snap1b, snap1)

        # Monotonic prefix append (500 -> 520) triggers Layer-3 incremental reuse with exact parity!
        ev_520 = _make_ev(520)
        snap2, eff_q2, now_s2, hit2 = v12_bridge._get_or_build_unified_v12_snapshot(ev_520, now=now, q_vec=q_vec, cutoff_turn=520)
        self.assertFalse(hit2)
        res_inc = snap2.mp_index.retrieve("Project Apollo", eff_q2, now_s2, cutoff_turn=520)
        self.assertGreaterEqual(snap2.mp_index.get_cache_stats()["layer3_incremental_reuses"], 1)

        # Fresh uncached reference must match bit-for-bit
        snap_fr, eff_q_fr, now_s_fr = v12_bridge._build_unified_v12_snapshot(ev_520, now=now, q_vec=q_vec, cutoff_turn=520)
        res_fr = snap_fr.mp_index.retrieve("Project Apollo", eff_q_fr, now_s_fr, cutoff_turn=520)
        self.assertEqual(res_inc.turn_ids, res_fr.turn_ids)

        # Mutated prefix (turn 10 edited) MUST fall back to full rebuild, NEVER reuse stale prefix!
        ev_520_mut = _make_ev(520, mutate_idx=10)
        snap3, eff_q3, now_s3, hit3 = v12_bridge._get_or_build_unified_v12_snapshot(ev_520_mut, now=now, q_vec=q_vec, cutoff_turn=520)
        self.assertFalse(hit3)
        _ = snap3.mp_index.retrieve("Project Orion", eff_q3, now_s3, cutoff_turn=520)
        self.assertEqual(snap3.mp_index.get_cache_stats()["layer3_incremental_reuses"], 0)
        self.assertEqual(snap3.mp_index.get_cache_stats()["layer3_full_rebuilds"], 1)
        v12_bridge.clear_v12_snapshot_cache()


if __name__ == "__main__":
    unittest.main()
