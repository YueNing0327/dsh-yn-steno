"""Public read paths must not share a cancellation decision between different texts."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import pytest

from reme.twinwake.projection import Evidence
from reme.twinwake.steno_v3 import five4_engine, l4_renderer
from reme.twinwake.steno_v3.due_runtime import DueRequest, DueSnapshotCache
from reme.twinwake.steno_v3.l0_auth import build_authorized_view
from reme.twinwake.steno_v3.pipeline import StenoV3Pipeline
from reme.twinwake.steno_v3.reme_adapter import (
    evidence_map_to_records,
    run_reme_multi_with_steno_v3,
    run_reme_with_steno_v3,
)

NOW = datetime.fromisoformat("2026-04-20T10:00:00+08:00")
THEN = "2026-04-19T15:00:00+08:00"
QUERY = "今天有什么安排？"
ACTIVE = "提醒我明天交房租。"
CANCEL = "取消了明天的会议。"
VERSION = "shared-file-v1"


@pytest.fixture(autouse=True)
def _cold_start(monkeypatch):
    monkeypatch.setattr(five4_engine, "_CANCEL_FLAG_CACHE", OrderedDict())


def _row(i, text, version=VERSION, **fields):
    record = dict(
        id=f"r{i}", turn=i, path="daily/day.md", start_line=i, end_line=i, session="s", timestamp=THEN,
        user=text, source_version=version,
    )
    return {**record, **fields}


def _evidence(rows):
    # The ordinary Evidence adapter derives a version from the projected body.
    return {
        r["id"]: Evidence(
            chunk=SimpleNamespace(metadata={"source_version": r["source_version"]}),
            source={
                **r, "time": r["timestamp"], "utterances": [{"speaker": "user", "text": r["user"]}],
            },
            body=r["user"], first_time=None, last_time=None,
        )
        for r in rows
    }


def _read(rows, route="raw", cache=None, **scope):
    due = DueRequest(cache or DueSnapshotCache(), NOW, "daily")
    if route == "raw":
        result = StenoV3Pipeline(due_request=due).run(query=QUERY, raw_records=rows, now=NOW, **scope)
    elif route == "multi":
        result = run_reme_multi_with_steno_v3(
            queries=[QUERY, "今日事项"], evidence_map={}, five4_turns=rows, now=NOW, due_request=due, **scope,
        )
    else:
        evidence = _evidence(rows) if route == "evidence" else {}
        result = run_reme_with_steno_v3(
            query=QUERY, evidence_map=evidence, five4_turns=[] if evidence else rows,
            now=NOW, due_request=due, **scope,
        )
    assert result.commit_ok
    assert result.final_tokens == l4_renderer.count_tokens(result.text) <= 4500
    return result, due.hits


@pytest.mark.parametrize("route", ["raw", "turns", "multi", "evidence"])
@pytest.mark.parametrize("cancel_first", [True, False])
def test_same_file_different_lines_have_independent_status(route, cancel_first):
    assert len(ACTIVE) == len(CANCEL)
    active, cancelled = (2, 1) if cancel_first else (1, 2)
    rows = [_row(active, ACTIVE), _row(cancelled, CANCEL)]
    result, hits = _read(rows, route)
    assert hits == {f"r{active}"}
    assert "【今日事项线索】" in result.text
    blocks = {sp.root_id: result.text[sp.char_start:sp.char_end] for sp in result.trace.delivered_spans}
    assert ACTIVE in blocks[f"r{active}"] and "已取消" not in blocks[f"r{active}"]
    assert CANCEL in blocks[f"r{cancelled}"] and "已取消" in blocks[f"r{cancelled}"]


@pytest.mark.parametrize("route", ["raw", "turns"])
@pytest.mark.parametrize("cancel_first", [True, False])
def test_equal_length_replacement_matches_cold_read_even_with_same_root(route, cancel_first):
    active, cancelled = [_row(1, ACTIVE)], [_row(1, CANCEL)]
    seed, target = (cancelled, active) if cancel_first else (active, cancelled)
    cache = DueSnapshotCache()
    _read(seed, route, cache)
    warm, hits = _read(target, route, cache)
    cold, expected = _read([{**target[0], "source_version": None}], route)
    assert hits == expected == ({"r1"} if cancel_first else set())
    assert warm.text == cold.text
    assert warm.trace.delivered_spans[0].source_version == VERSION


def test_projected_evidence_and_automatic_versions_remain_independent():
    rows = [_row(1, CANCEL), _row(2, ACTIVE)]
    projected = evidence_map_to_records(_evidence(rows))
    assert all("source_version" not in r for r in projected)
    for raw in (projected, [dict(r, source_version=None) for r in rows]):
        view = build_authorized_view(query=QUERY, raw_records=raw, now=NOW)
        assert len({r.source_version for r in view.records}) == 2
        assert five4_engine.build_links_and_status(view.records)[2] == {"r1": "cancelled"}


def test_reusing_file_version_between_scopes_cannot_mute_another_schedule():
    _read([_row(1, CANCEL)], domain="alpha")
    row = _row(1, ACTIVE, path="other/day.md", session="another")
    result, hits = _read([row], domain="beta", allowed_paths={row["path"]})
    assert hits == {"r1"} and "已取消" not in result.text


@pytest.mark.parametrize(
    "scope, edit",
    [
        ({"cutoff_turn": 1}, {}),
        ({"revoked_ids": {"r2"}}, {}),
        ({"allowed_paths": {"daily/day.md"}}, {"path": "elsewhere.md"}),
        ({}, {"known_at": "2026-04-21T10:00:00+08:00"}),
        ({}, {"timestamp": "2026-04-21T10:00:00+08:00"}),
    ],
)
def test_filtered_record_cannot_seed_or_replay_a_cancel_flag(scope, edit):
    seed = _row(2, CANCEL)
    _read([seed])
    rows = [_row(1, ACTIVE), {**seed, **edit}]
    result, hits = _read(rows, **scope)
    assert result.trace.l0_admitted == 1
    assert hits == {"r1"} and CANCEL not in result.text and "已取消" not in result.text


def test_late_revocation_still_strips_all_clues():
    seen = set()

    def check(root, path, version):
        assert version == VERSION
        if root in seen:
            return False
        seen.add(root)
        return True

    result, hits = _read([_row(1, ACTIVE)], live_auth_checker=check)
    assert hits == {"r1"}
    assert not result.trace.delivered_spans
    assert ACTIVE not in result.text and "【今日事项线索】" not in result.text


def test_explicit_cancel_is_not_masked_by_previous_text_result():
    _read([_row(1, ACTIVE)])
    result, hits = _read([_row(1, ACTIVE, five4_op="cancel")])
    assert not hits and "已取消" in result.text and "【今日事项线索】" not in result.text


def test_lexical_cancellation_blocks_stale_date_clue_after_live_record():
    _read([_row(1, ACTIVE)], "turns")
    result, hits = _read([_row(2, CANCEL, date_clue_text="今日有会")], "turns")
    assert not hits and "已取消" in result.text
    assert not result.plan.p2_date_clues and "【今日事项线索】" not in result.text


def test_text_only_and_user_records_with_equal_length_do_not_share_flags():
    rows = [dict(_row(1, ""), text=CANCEL), _row(2, ACTIVE)]
    view = build_authorized_view(query=QUERY, raw_records=rows, now=NOW)
    assert five4_engine.build_links_and_status(view.records)[2] == {"r1": "cancelled"}


def test_interleaved_domains_match_independent_reads():
    cache = DueSnapshotCache()

    def task(i):
        active = bool(i % 2)
        result, hits = _read(
            [_row(1, ACTIVE if active else CANCEL)], "turns", cache, domain=str(i % 4),
        )
        return hits == ({"r1"} if active else set()) and ("已取消" in result.text) != active

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(task, range(32)))


def test_cancel_cache_is_bounded_without_retaining_user_text_or_version_ids(monkeypatch):
    monkeypatch.setattr(five4_engine, "_CANCEL_FLAG_CACHE_MAXSIZE", 2)
    for text in (CANCEL, ACTIVE, "提醒我明天交电费。"):
        _read([_row(1, text)])
    entries = five4_engine._CANCEL_FLAG_CACHE
    assert len(entries) == 2
    assert all(isinstance(key, bytes) and len(key) == 16 and isinstance(value, bool) for key, value in entries.items())
