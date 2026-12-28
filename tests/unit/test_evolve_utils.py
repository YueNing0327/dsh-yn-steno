"""Tests for shared evolve helpers."""

from pathlib import Path
import tempfile

import pytest

from reme.steps.evolve._evolve import agent_reply_result_text, scan_day_files


def _touch(path: Path, text: str = "content") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_agent_reply_result_text_uses_portable_result():
    """Callers use final text selected by the wrapper, without inspecting native data."""
    reply = {
        "result": "final text",
        "status": "completed",
        "raw": {
            "content": [
                {"type": "thinking", "thinking": "hidden"},
                {"type": "text", "text": "intermediate text"},
                {"type": "tool_call", "name": "write"},
                {"type": "text", "text": "final text"},
            ],
        },
    }

    assert agent_reply_result_text(reply) == "final text"


def test_agent_reply_result_text_trims_result():
    """Text formatting does not depend on the presence of native content blocks."""
    reply = {"result": " fallback text \n", "status": "completed", "raw": {}}

    assert agent_reply_result_text(reply) == "fallback text"


@pytest.mark.parametrize("status", ["failed", "interrupted", "waiting"])
def test_agent_reply_result_text_rejects_incomplete_replies(status):
    """Partial text must not turn an incomplete invocation into a success."""
    with pytest.raises(RuntimeError, match=status):
        agent_reply_result_text({"result": "partial text", "status": status, "error": None})


def test_agent_reply_result_text_preserves_error_message():
    """Provider failures remain actionable to the caller."""
    with pytest.raises(RuntimeError, match="rate limit"):
        agent_reply_result_text({"result": "", "status": "failed", "error": "rate limit"})


def test_scan_day_files_includes_only_markdown_day_files():
    """Scan day indexes and nested Markdown notes without including YAML products."""
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        _touch(workspace / "daily" / "2026-05-28.md")
        _touch(workspace / "daily" / "2026-05-28" / "session.md")
        _touch(workspace / "daily" / "2026-05-28" / "auth-refactor" / "notes.md")
        _touch(workspace / "daily" / "2026-05-28" / "interests.yaml")

        assert scan_day_files(workspace, "2026-05-28", "daily") == [
            "daily/2026-05-28.md",
            "daily/2026-05-28/auth-refactor/notes.md",
            "daily/2026-05-28/session.md",
        ]
