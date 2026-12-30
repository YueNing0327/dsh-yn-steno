"""Synthetic-only Clockwork isolation, retrieval and rendered-output checks."""
from datetime import datetime
import os
import unittest
from unittest.mock import patch

from reme.twinwake.steno_v3.clockwork_gate import ClockGate
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.due_time_index import DueTimeIndex, apply_due_time_boost
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.l1_channels import build_verbatim_channel
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline

NOW = datetime.fromisoformat("2026-04-20T10:00:00+08:00")
STRONG = "请提醒我明天15点必须提交项目报告"
TODAY = "[2026-04-20 (今日事项)] "
BANNER = "【今日事项线索】"


def row(text=STRONG, i=1, **kwargs):
    return dict(id=f"r{i}", user=text, turn=i, timestamp=f"2026-04-19T08:0{i}:00+08:00", **kwargs)


def snapshot(query, *rows):
    return build_authorized_view(query=query, raw_records=rows, now=NOW)


class ClockTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, STENO_351_CLOCK_GATE="full", STENO_351_CLOCK_MAX_ACTIVE="2")
        env.start()
        self.addCleanup(env.stop)

    def decide(self, query, text=STRONG, status=None):
        view = snapshot(query, row(text))
        gate = ClockGate.create(query, NOW, view.records)
        return gate.decide(TODAY + text, view.records[0], status)

    def test_modes(self):
        for query, mode, allow in (
            ("别提醒我", "closed", False), ("我很难受", "quiet", False),
            ("回顾过去的日程", "historical", False), ("会议改期了", "updating", False),
            ("帮我调试代码", "focused", True), ("顺便说一下", "incidental", True),
            ("早上好", "ordinary", True), ("今天有什么安排", "explicit_schedule", True),
        ):
            with self.subTest(mode=mode):
                d = self.decide(query)
                self.assertEqual((d.mode, d.allow_banner, d.allow_retrieval_boost), (mode, allow, allow))
        for weak in ("提醒我明天提交作业", "明天15点必须提交作业", "请提醒我明天15点开会"):
            self.assertFalse(self.decide("专注写代码", weak).allow_banner)
        self.assertFalse(self.decide("顺便问问", "明天15点开会").allow_banner)
        self.assertTrue(self.decide("顺便问问", "明天预约了牙医").allow_banner)
        self.assertTrue(self.decide("顺便问问", "明天材料截止").allow_banner)

    def test_weak_expired_invalid_or_inactive(self):
        for text in (
            "明天也许要开会", "如果明天必须提交申请", "我希望明天预约体检", "明天开会",
            "明天可能提醒我开会", "明天晴天。预约了牙医", "明天晴天，预约了牙医",
            "明天或后天提醒我开会", "明天9点必须开会", "明天25点必须开会",
            "明天预约体检已经完成", "提醒我明天开会，后来取消了", "明天只是晴天", "明天提醒我",
        ):
            with self.subTest(text=text):
                self.assertFalse(self.decide("你好", text).allow_banner)
        for status in ("superseded", "cancelled", "completed", "revoked"):
            self.assertFalse(self.decide("你好", status=status).allow_banner)

    def test_both_sources_and_zero_overlap(self):
        for explicit in (False, True):
            for query, text, expected in (
                ("早上好", "后天预约了体检", False),
                ("聊聊体检", "后天预约了体检", True),
                ("明天有空吗", "后天预约了体检", True),
                ("早上好", "请提醒我后天去体检", True),
                ("今天有什么安排", "后天预约了体检", False),
                ("先别提醒我", "请提醒我后天去体检", False),
            ):
                with self.subTest(explicit=explicit, query=query, text=text):
                    clue = "[2026-04-21 (明日事项)] " + text if explicit else ""
                    view = snapshot(query, row(text, date_clue_text=clue))
                    items = build_verbatim_channel(view, precomputed_bm25=[0.0])
                    self.assertEqual(any(it.date_clue_text for it in items), expected)

    def test_future_conflict_and_explicit_metadata(self):
        text = "2026-04-25预约了体检"
        view = snapshot("2026-04-25有什么安排", row(text))
        clues = build_verbatim_channel(view)
        self.assertTrue(any("日程冲突线索" in item.date_clue_text for item in clues))
        for bad in (TODAY + STRONG, "[2026-02-30 (今日事项)] " + text, TODAY + text, "明天提醒我"):
            self.assertFalse(build_verbatim_channel(snapshot("你好", row(text, date_clue_text=bad))))

    def test_due_rank_and_render_separation(self):
        view = snapshot("不要提醒我，只说项目报告", row())
        results = {}
        for arm in ("off", "unrecognized", "render_only", "full"):
            os.environ["STENO_351_CLOCK_GATE"] = arm
            request = DueRequest(DueSnapshotCache(), NOW, "daily")
            scores = {"r1": 0.25}
            _, rank = request.apply(view, view.query, scores, {})
            result = StenoV3Pipeline(due_request=request).run_view(view, external_rank_scores=scores)
            self.assertTrue(result.commit_ok)
            self.assertLessEqual(result.final_tokens, 4500)
            self.assertIn(STRONG, result.text)
            self.assertEqual(BANNER in result.text, arm in ("off", "unrecognized"))
            self.assertEqual(request.hits, set() if arm == "full" else {"r1"})
            self.assertEqual(scores, {"r1": 0.25})
            self.assertEqual(rank["r1"], 0.25 if arm == "full" else 0.75)
            results[arm] = result
        self.assertEqual(results["off"].text.encode(), results["unrecognized"].text.encode())
        self.assertEqual(results["off"].trace.l2_primary_ids, results["render_only"].trace.l2_primary_ids)
        self.assertEqual(results["off"].trace.l1_channel_counts, results["render_only"].trace.l1_channel_counts)

    def test_intraday_expiry_and_future_conflict_due(self):
        index = DueTimeIndex()
        index.ingest_records([
            dict(row("请提醒我30分钟后开会"), timestamp="2026-04-20T09:25:00+08:00"),
            dict(row("请提醒我30分钟后提交报告", 2), timestamp="2026-04-20T09:45:00+08:00"),
            row("2026-04-25预约了体检", 3),
        ])
        self.assertEqual(set(apply_due_time_boost(index, "你好", NOW, {})[1]), {"r2"})
        self.assertEqual(set(apply_due_time_boost(index, "2026-04-25有什么安排", NOW, {})[1]), {"r3"})

    def test_cap_dedup_and_recent_reminder(self):
        rows = [row(), row(STRONG.replace("请", ""), 2), row("提醒我明天参加面试", 3), row("提醒我明天去体检", 4)]
        for arm in ("render_only", "full"):
            for limit in (0, 1, 2):
                os.environ.update(STENO_351_CLOCK_GATE=arm, STENO_351_CLOCK_MAX_ACTIVE=str(limit))
                req = DueRequest(DueSnapshotCache(), NOW, "daily")
                result = StenoV3Pipeline(due_request=req).run_view(
                    snapshot("早上好", *rows), external_rank_scores={r["id"]: 1 for r in rows},
                )
                self.assertTrue(result.commit_ok)
                self.assertEqual(len(result.plan.p2_date_clues), limit)
                self.assertLessEqual(result.text.count("今日事项)]"), limit)
                if arm == "full":
                    self.assertEqual(len(req.hits), limit)
        other = dict(row("谢谢", 2, assistant="提醒你今天15点必须提交项目报告"), timestamp="2026-04-20T09:55:00+08:00")
        self.assertFalse(build_verbatim_channel(snapshot("你好", row(), other)))
        self.assertTrue(build_verbatim_channel(snapshot("今天有什么安排", row(), other)))

    def test_invalidated_due_no_five4_reappearance(self):
        view = snapshot("今天有什么安排", row(), row("取消项目报告", 2, supersedes_ids=["r1"]))
        req = DueRequest(DueSnapshotCache(), NOW, "daily")
        result = StenoV3Pipeline(due_request=req).run_view(view, external_rank_scores={"r1": 1, "r2": 2})
        self.assertFalse(req.hits)
        self.assertNotIn(BANNER, result.text)

    def test_top_level_status_and_duplicate_notes(self):
        for status in ("completed", "cancelled", "superseded", "revoked"):
            view = snapshot("你好", row(status=status, extra={"status": "active"}))
            self.assertFalse(build_verbatim_channel(view))
            self.assertEqual(DueRequest(DueSnapshotCache(), NOW, "daily").apply(view, "你好", {}, {})[1], {})
        view = snapshot("你好", row(), row(STRONG.replace("请", ""), 2))
        self.assertEqual(sum(bool(i.date_clue_text) for i in build_verbatim_channel(view)), 1)

    def test_off_does_not_copy_top_level_status(self):
        with patch.dict(os.environ, STENO_351_CLOCK_GATE="off", STENO_351_UPDATE_BADGE="off"):
            self.assertNotIn("status", snapshot("你好", row(status="completed")).records[0].extra)

    def test_five4_only_implicit_change(self):
        old = row("明天预约了牙医复查")
        for update in ("牙医复查取消了", "牙医复查改期到下周", "牙医复查已经完成"):
            view = snapshot("今天有什么安排", old, row(update, 2))
            self.assertFalse(any(i.date_clue_text for i in build_verbatim_channel(view)))
        other = snapshot("今天有什么安排", old, row("聚餐取消了", 2))
        self.assertTrue(any(i.date_clue_text for i in build_verbatim_channel(other)))
