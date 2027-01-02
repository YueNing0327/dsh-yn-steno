"""Semantics and isolation for scoped lexical flag lookups."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import Barrier
from types import SimpleNamespace

import pytest

from reme.twinwake.nextgen_v12 import _recall_utils as utils

SWITCH = "STENO_353_NARROW_ENV"
FIX = "STENO_35_FIX4_LEX_GRAPH"
RC2 = "STENO_35_RC2_ENABLED"
GA = "STENO_35_GA_ENABLED"
FRONTIER = "STENO_35_FRONTIER_ENABLED"


@pytest.fixture
def env(monkeypatch):
    fake = {}
    monkeypatch.setattr(utils, "os", SimpleNamespace(environ=fake))
    return fake


def lookup():
    return utils._is_fix4_lex_graph_enabled()


def test_narrow_default_off_strict_opt_in_and_reversible(env, monkeypatch):
    calls = []
    original = utils._resolve_steno_35_env

    def recording():
        calls.append(True)
        return original()

    monkeypatch.setattr(utils, "_resolve_steno_35_env", recording)
    with utils.steno_35_mode_override({FIX: "1"}):
        for value in (None, "", "true", "0", "1 ", "yes"):
            if value is not None:
                env[SWITCH] = value
            assert lookup()
        assert len(calls) == 6
        env[SWITCH] = "1"
        assert lookup()
        assert len(calls) == 6
        with utils.steno_35_mode_override({SWITCH: "0"}):
            assert lookup()
        assert len(calls) == 7
        assert lookup()
        assert len(calls) == 7


def test_narrow_does_not_iterate_over_unrelated_environment(monkeypatch):
    class NarrowOnly(dict):
        def __iter__(self):
            raise AssertionError("unexpected env scan")

        def keys(self):
            raise AssertionError("unexpected env scan")

        def items(self):
            raise AssertionError("unexpected env scan")

    env = NarrowOnly({SWITCH: "1", GA: "true"})
    monkeypatch.setattr(utils, "os", SimpleNamespace(environ=env))
    with utils.steno_35_mode_override({FIX: ""}):
        assert lookup()
        env[GA] = "0"
        assert not lookup()
        env[FRONTIER] = "yes"
        assert lookup()
        with utils.steno_35_mode_override({FIX: "0"}):
            assert not lookup()


def test_narrow_matches_legacy_multilevel_lookup(env):
    for raw in product((None, "", "1", "0", " yes ", "faLse"), repeat=4):
        env.clear()
        env.update({name: value for name, value in zip((FIX, RC2, GA, FRONTIER), raw) if value is not None})
        for override in ({}, {RC2: "0", FIX: ""}, {GA: "On", FRONTIER: "0"}, {FIX: "0", FRONTIER: "1"}):
            with utils.steno_35_mode_override(override):
                env[SWITCH] = "0"
                before = lookup()
                with utils.steno_35_mode_override({SWITCH: "1"}):
                    assert lookup() is before
                    with utils.steno_35_mode_override({FIX: "1"}):
                        assert lookup()
                    assert lookup() is before
                assert lookup() is before


def test_narrow_exception_reset_and_source_copy(env):
    env.update({SWITCH: "1", GA: "0"})
    outer = {RC2: "1"}
    with utils.steno_35_mode_override(outer):
        outer[RC2] = "0"
        assert lookup()
        with pytest.raises(LookupError):
            with utils.steno_35_mode_override({FIX: "0"}):
                assert not lookup()
                raise LookupError
        assert lookup()
    assert not lookup()


def test_narrow_concurrent_threads(env):
    env.update({SWITCH: "1", GA: "0"})
    barrier = Barrier(2, timeout=30)

    def worker(exp):
        with utils.steno_35_mode_override({RC2: str(int(exp))}):
            barrier.wait()
            for _ in range(100):
                assert lookup() is exp
            with utils.steno_35_mode_override({FIX: str(int(not exp))}):
                barrier.wait()
                assert lookup() is not exp
            assert lookup() is exp
        return lookup()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(worker, (True, False))) == [False, False]


def test_narrow_concurrent_tasks(env):
    env.update({SWITCH: "1", GA: "0"})

    async def worker(exp):
        with utils.steno_35_mode_override({FRONTIER: str(int(exp))}):
            await asyncio.sleep(0)
            assert lookup() is exp
            with utils.steno_35_mode_override({RC2: "0", FIX: str(int(not exp))}):
                await asyncio.sleep(0)
                assert lookup() is not exp
            assert lookup() is exp
        return lookup()

    async def run():
        assert await asyncio.gather(worker(True), worker(False)) == [False, False]

    asyncio.run(run())


def test_narrow_lexical_and_entities_are_equal(env):
    text = "今天的工作安排 Alice wrote BuildAlpha42 — 12月5日，计划？"
    turn = {"user": text, "assistant": "测试" * 650 + " LastItem42"}
    for override in ({RC2: "0"}, {RC2: "1"}, {FIX: "0", GA: "1"}, {FRONTIER: "true"}):
        with utils.steno_35_mode_override(override):
            env[SWITCH] = "0"
            tokens = utils.tokenize_lexical(text)
            entities = utils._extract_turn_entities(turn)
            env[SWITCH] = "1"
            assert utils.tokenize_lexical(text) == tokens
            assert utils._extract_turn_entities(turn) == entities
