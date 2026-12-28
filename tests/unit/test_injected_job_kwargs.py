"""Tests for the server-owned ``injected_job_kwargs`` wrapper mechanism.

Each agent wrapper merges these kwargs into every job tool call after
receiving the model's arguments, rejects model-supplied conflicts, and hides
the injected keys from the tool schema exposed to the model.
"""

# pylint: disable=protected-access,missing-function-docstring


import pytest

from reme.components.agent_wrapper import AsAgentWrapper, BaseAgentWrapper, CcAgentWrapper
from reme.schema import Response


class _Job:
    """Minimal job double recording every call."""

    def __init__(self, name="write"):
        self.name = name
        self.description = "Write a note"
        self.parameters = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["path", "content", "date"],
        }
        self.calls: list[dict] = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return Response(answer="done")


# -- base helpers ---------------------------------------------------------------


def test_merge_rejects_model_supplied_conflicts():
    injected = {"_allowed_paths": ["daily/a.md"], "date": "2025-06-01"}
    merged = BaseAgentWrapper._merge_injected_job_kwargs({"path": "daily/a.md"}, injected)
    assert merged == {"path": "daily/a.md", "_allowed_paths": ["daily/a.md"], "date": "2025-06-01"}

    with pytest.raises(ValueError, match="cannot be provided by the model: _allowed_paths, date"):
        BaseAgentWrapper._merge_injected_job_kwargs(
            {"_allowed_paths": ["anywhere"], "date": "1999-01-01"},
            injected,
        )


def test_strip_injected_parameters_hides_keys_from_schema():
    job = _Job()
    stripped = BaseAgentWrapper._strip_injected_parameters(job.parameters, {"date": "2025-06-01"})
    assert "date" not in stripped["properties"]
    assert stripped["required"] == ["path", "content"]
    # Underscore keys never appear in schemas; stripping is a no-op then.
    untouched = BaseAgentWrapper._strip_injected_parameters(job.parameters, {"_allowed_paths": ["x"]})
    assert untouched["properties"].keys() == job.parameters["properties"].keys()
    # The original job schema is never mutated.
    assert "date" in job.parameters["properties"]


def test_search_injection_exposes_only_query():
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "min_score": {"type": "number"},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
        },
        "required": ["query"],
    }
    injected = {
        "limit": 20,
        "min_score": 0.0,
        "start_date": None,
        "end_date": "2026-07-20",
    }

    stripped = BaseAgentWrapper._strip_injected_parameters(parameters, injected)

    assert stripped["properties"] == {"query": {"type": "string"}}
    assert stripped["required"] == ["query"]


# -- AgentScope wrapper -----------------------------------------------------------


@pytest.mark.asyncio
async def test_as_tool_injects_kwargs_and_rejects_conflicts():
    job = _Job()
    tool = AsAgentWrapper._make_tool(job, "ctx-1", {"_allowed_paths": ["daily/a.md"], "date": "2025-06-01"})

    assert "date" not in tool.input_schema["properties"]
    assert tool.input_schema["required"] == ["path", "content"]

    await tool.call(path="daily/a.md", content="hi")
    assert job.calls == [
        {
            "path": "daily/a.md",
            "content": "hi",
            "_allowed_paths": ["daily/a.md"],
            "date": "2025-06-01",
            "tool_context_id": "ctx-1",
        },
    ]

    with pytest.raises(ValueError, match="cannot be provided by the model"):
        await tool.call(path="daily/a.md", content="hi", _allowed_paths=["everything"])
    assert len(job.calls) == 1


@pytest.mark.asyncio
async def test_as_tool_without_injection_keeps_original_schema():
    job = _Job()
    tool = AsAgentWrapper._make_tool(job)
    assert tool.input_schema["required"] == ["path", "content", "date"]

    await tool.call(path="a.md", content="x", date="2025-06-01")
    assert job.calls == [{"path": "a.md", "content": "x", "date": "2025-06-01"}]


# -- Claude Code wrapper ----------------------------------------------------------


@pytest.mark.asyncio
async def test_cc_tool_injects_kwargs_and_rejects_conflicts():
    job = _Job()
    tool = CcAgentWrapper._make_tool(job, "ctx-1", {"_allowed_paths": ["daily/a.md"]})

    assert "_allowed_paths" not in tool.input_schema["properties"]

    result = await tool.handler({"path": "daily/a.md", "content": "hi", "date": "2025-06-01"})
    assert result["is_error"] is False
    assert job.calls == [
        {
            "path": "daily/a.md",
            "content": "hi",
            "date": "2025-06-01",
            "_allowed_paths": ["daily/a.md"],
            "tool_context_id": "ctx-1",
        },
    ]

    with pytest.raises(ValueError, match="cannot be provided by the model"):
        await tool.handler({"path": "daily/a.md", "content": "hi", "_allowed_paths": ["everything"]})
    assert len(job.calls) == 1
