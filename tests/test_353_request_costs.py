"""Deterministic cost optimizations must not change packing or authorization."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest

from reme.twinwake.steno_v3 import (
    PipelineProfile,
    StenoV3Pipeline,
    diagnostic_events,
    l1_channels,
    l3_arbiter,
    l4_renderer,
    pipeline,
)

LEXICAL = "STENO_353_REUSE_BM25"
DRAFT = "STENO_353_DRAFT_BPE"


def test_exact_draft_boundaries(monkeypatch):
    counter = l4_renderer._new_draft_counter()
    if counter is l4_renderer.count_tokens:
        pytest.skip("optimized cl100k pre-tokenizer unavailable")
    actual = l4_renderer.count_tokens
    calls = []

    def track(text):
        calls.append(text)
        return actual(text)

    monkeypatch.setattr(l4_renderer, "count_tokens", track)
    for prefix, space, suffix in product(
        ("", "1234567", "don't", "好。", "🐱", "\ud800", "🙂\u0301", ".", ".....", "\0"),
        ("", "\t", "\n", "\r", " \n\n", "\r\n\r", "\u00a0", "\u2028\n\t "),
        ("[user]", "【原话】", "[", "【", "[\udfff", " [user]", "测试", "\n", ""),
    ):
        text = prefix + space + "\n" + suffix
        assert counter(text) == actual(text)
    fresh = l4_renderer._new_draft_counter()
    calls.clear()
    left = "货架！\n\n"
    assert fresh(left + "[first]") == actual(left + "[first]")
    assert fresh(left + "[second]") == actual(left + "[second]")
    assert calls.count(left) == 1
    l4_renderer._new_draft_counter()(left + "[second]")
    assert calls.count(left) == 2


@pytest.mark.parametrize("enc", [None, SimpleNamespace(name="cl100k_base", _pat_str="changed")])
def test_unknown_tokenizer_keeps_full_count(monkeypatch, enc):
    monkeypatch.setattr(l4_renderer, "_get_cl100k_encoder", lambda: enc)
    assert l4_renderer._new_draft_counter() is l4_renderer.count_tokens


def _rows(count=33):
    return [
        dict(
            id=f"r{i}",
            turn=i,
            path="sessions/mock.jsonl",
            session_id="one",
            start_line=i,
            timestamp="2026-01-01T01:00:00Z",
            user=f"货架编号<{i}>",
            assistant=f"核对 {i}。\n[收到] 确认了吗？" * (2 + i % 6),
        )
        for i in range(1, count + 1)
    ]


def _read(rows, *, due=None, multi=False, **args):
    profile = PipelineProfile(max_primary=8, total_budget=1400)
    pipe = StenoV3Pipeline(profile=profile, due_request=due)
    data = dict(raw_records=rows, now="2026-01-01T02:00:00Z", request_id="same", **args)
    scores = {row["id"]: -i for i, row in enumerate(rows[:20])}
    with diagnostic_events.observe_exits() as events:
        if multi:
            result = pipe.run_multi_query(
                queries=["货架", "核对"],
                external_rank_scores_list=[scores, scores],
                r4_ids=scores,
                **data,
            )
        else:
            result = pipe.run(query="货架", external_rank_scores=scores, r4_ids=scores, **data)
        assert events and not events.errors
    assert result.final_tokens == l4_renderer.count_tokens(result.text) <= profile.total_budget
    return replace(result, trace=replace(result.trace, elapsed_ms=0.0)), events.events, events.outcomes


@pytest.fixture
def costs(monkeypatch):
    for k in (DRAFT, LEXICAL):
        monkeypatch.delenv(k, raising=False)
    for k in ("STENO_351_TRACE_EXIT", "STENO_BALANCED_REFILL", "STENO_34_ENABLED"):
        monkeypatch.setenv(k, "1")
    calls = []
    lexical = l1_channels._bm25f_scores
    draft = l3_arbiter._new_draft_counter

    def track(query, records):
        calls.append("lexical")
        return lexical(query, records)

    def factory():
        calls.append("draft")
        return draft()

    monkeypatch.setattr(pipeline, "_bm25f_scores", track)
    monkeypatch.setattr(l1_channels, "_bm25f_scores", track)
    monkeypatch.setattr(l3_arbiter, "_new_draft_counter", factory)
    return calls


def test_same_view_only(monkeypatch, costs):
    rows = _rows()
    initial = _read(rows)
    assert initial[0].commit_ok and initial[0].text
    # In Steno 3.5.4+, STENO_353_DRAFT_BPE defaults to enabled ("1") for zero-diff BPE acceleration.
    assert costs == ["lexical", "draft", "lexical"]
    for lex, bpe in product((0, 1), repeat=2):
        monkeypatch.setenv(LEXICAL, str(lex))
        monkeypatch.setenv(DRAFT, str(bpe))
        costs.clear()
        assert _read(rows) == initial
        assert costs.count("lexical") == 2 - lex
        assert costs.count("draft") == bpe

    class ReplacedView:
        invalidated_ids = frozenset()

        def apply(self, view, query, scores, statuses):
            return replace(view), scores

    costs.clear()
    assert _read(rows, due=ReplacedView()) == initial
    assert costs.count("lexical") == 2
    costs.clear()
    # The full union on tiny pools can bypass RC1 without requesting scores.
    rows = _rows(300)
    fused = _read(rows, multi=True)
    assert costs.count("lexical") >= 3
    monkeypatch.setenv(LEXICAL, "0")
    monkeypatch.setenv(DRAFT, "0")
    assert _read(rows, multi=True) == fused


def test_revoke_edit_and_live_gate(monkeypatch, costs):
    rows = _rows()
    target = _read(rows)[0].trace.delivered_spans[0].root_id
    revised = [dict(r, user="货架已售出") if r["id"] == target else r for r in rows]
    results = []
    for on in ("0", "1"):
        monkeypatch.setenv(LEXICAL, on)
        monkeypatch.setenv(DRAFT, on)
        checks = []

        def reject(root, path, version):
            checks.append((root, path, version))
            # Admit at L0, then revoke during L4.
            return len(checks) <= len(rows) or root != target

        original = _read(rows)
        edited = _read(revised)
        revoked = _read(revised, revoked_ids={target})
        denied = _read(rows, live_auth_checker=reject)
        assert edited[0].text != original[0].text
        assert target not in {s.root_id for s in revoked[0].trace.delivered_spans}
        assert checks and denied[0].commit_reject_reason.startswith("revoked_stripped:")
        assert target not in {s.root_id for s in denied[0].trace.delivered_spans}
        results.append((original, edited, revoked, denied, checks))
    assert results[0] == results[1]
