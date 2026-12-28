"""Shared helpers for evolve steps."""

import datetime
from pathlib import Path

import yaml
from agentscope.message import Msg

from ...schema import AgentReply, Response
from ...utils.timezone_utils import resolve_timezone


def now(timezone: str | None = None) -> datetime.datetime:
    """Return an aware datetime using the same timezone rules as scheduled jobs."""
    return datetime.datetime.now(resolve_timezone(timezone))


def workspace_dir(step) -> Path:
    """Get workspace directory."""
    return step.file_store.workspace_path.resolve()


def daily_dir(step) -> str:
    """Get daily directory."""
    return step.config_value("daily_dir")


def today(step, explicit: str = "") -> str:
    """Get today's date."""
    if explicit.strip():
        return explicit.strip()
    tz = step.app_context.app_config.timezone if step.app_context is not None else None
    return now(tz).strftime("%Y-%m-%d")


def recent_dates(day: str, n_days: int) -> list[str]:
    """Return the inclusive recent-date window ending at ``day``."""
    try:
        base = datetime.date.fromisoformat(day)
    except ValueError:
        return [day] if day else []
    n = max(int(n_days or 1), 1)
    return [(base - datetime.timedelta(days=i)).isoformat() for i in range(n - 1, -1, -1)]


def previous_dates(day: str, n_days: int) -> list[str]:
    """Get previous dates before ``day``."""
    try:
        base = datetime.date.fromisoformat(day)
    except ValueError:
        return []
    return [(base - datetime.timedelta(days=i)).isoformat() for i in range(1, max(n_days, 0) + 1)]


def scan_day_files(workspace: Path, day: str, daily: str) -> list[str]:
    """Scan Markdown day-index and note files."""
    out: list[str] = []
    day_index = workspace / daily / f"{day}.md"
    if day_index.is_file():
        out.append(day_index.relative_to(workspace).as_posix())
    daily_root = workspace / daily / day
    if daily_root.is_dir():
        out.extend(p.relative_to(workspace).as_posix() for p in sorted(daily_root.rglob("*.md")) if p.is_file())
    return out


def pack_paths(
    workspace: Path,
    paths: list[str],
    *,
    limit_per_file: int = 60000,
    max_total_chars: int | None = None,
) -> str:
    """Pack paths into a single string.

    YAML front matter is stripped from each file; only the body is packed.

    With ``max_total_chars`` set, blocks are packed in the given order until
    the accumulated size would exceed the budget; the first file is always
    kept and a trailer records how many files were omitted.
    """
    blocks: list[str] = []
    total = 0
    for index, rel in enumerate(paths):
        target = workspace / rel
        if not target.is_file():
            block = f"### {rel}\n(file not found)\n"
        else:
            try:
                raw = target.read_text(encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                block = f"### {rel}\n(error reading: {type(e).__name__}: {e})\n"
            else:
                text = strip_frontmatter(raw)[1]
                suffix = "\n\n[truncated]\n" if len(text) > limit_per_file else ""
                block = f"### {rel}\n{text[:limit_per_file]}{suffix}\n"
        if max_total_chars is not None and index > 0 and total + len(block) > max_total_chars:
            omitted = len(paths) - index
            blocks.append(f"(omitted {omitted} file(s) to stay within the {max_total_chars}-char total budget)")
            break
        blocks.append(block)
        total += len(block)
    return "\n".join(blocks)


def clean_paths(raw_paths, allowed: set[str]) -> list[str]:
    """Filter and deduplicate paths against an allowed set."""
    if not isinstance(raw_paths, list):
        return []
    out: list[str] = []
    for item in raw_paths:
        path = str(item or "").strip()
        if path in allowed and path not in out:
            out.append(path)
    return out


def format_history(messages: list[Msg], include_timestamp: bool = True) -> str:
    """Render a conversation slice as a human-readable transcript."""
    lines: list[str] = []
    for msg in messages:
        text = (msg.get_text_content() or "").strip()
        if not text:
            continue
        speaker = msg.name or msg.role or "?"
        header = f"[{speaker} @ {msg.created_at}]" if include_timestamp else f"[{speaker}]"
        lines.append(f"{header}\n{text}")
    return "\n\n".join(lines) or "(empty)"


def agent_reply_result_text(reply_result: AgentReply) -> str:
    """Require a completed invocation and return its backend-neutral final text."""
    status = reply_result["status"]
    if status != "completed" or reply_result.get("error") is not None:
        raise RuntimeError(reply_result.get("error") or f"Agent reply ended: {status}")
    return reply_result["result"].strip()


def passthrough_response(step, skip_key: str) -> Response:
    """Return a success response when a short-circuit flag is set (INV-7).

    Short-circuited rounds never write interests.yaml or checkpoint catalogs;
    the job still reports success so the skipped round is not counted as a failure.
    """
    assert step.context is not None
    response = step.context.response
    response.success = True
    flag = step.context.get(skip_key)
    if isinstance(flag, dict):
        reason = str(flag.get("reason") or "skipped")
    else:
        reason = str(flag or "skipped")
    response.answer = f"Skipped: {reason}"
    step.logger.info(f"[{step.name}] short-circuit via {skip_key!r} reason={reason}")
    return response


def strip_frontmatter(text: str) -> tuple[dict, str]:
    """Split leading ``---`` YAML frontmatter blocks from the body.

    Handles files with several consecutive frontmatter blocks; returns
    ``(merged_meta, body)``. A block is consumed only when it parses to a
    mapping **and** it is structurally part of the metadata run: the first
    block may be preceded by leading whitespace, while every later block has
    to follow the previous block's closing ``---`` with no blank line in
    between. A blank line is the metadata/body boundary, so whatever follows
    is kept verbatim as Markdown even when it would itself parse as a mapping
    (a ``#`` heading is a YAML comment and ``Instruction: ...`` is a valid
    mapping, so parseability alone cannot tell metadata from body). On
    parse/construction errors or non-mapping YAML, stop and preserve the
    remaining text rather than risk discarding Markdown.
    """
    meta: dict = {}
    body = (text or "").lstrip()
    while body.startswith("---"):
        rest = body[3:]
        end = rest.find("\n---")
        if end < 0:
            break
        block = rest[:end]
        try:
            data = yaml.safe_load(block)
        except (yaml.YAMLError, ValueError):
            break
        if not isinstance(data, dict):
            break
        for key, value in data.items():
            meta.setdefault(str(key), value)
        tail = rest[end + 4 :]
        nxt = tail.lstrip("\n")
        if len(tail) - len(nxt) > 1 or not nxt.startswith("---"):
            body = tail
            break
        body = nxt
    return meta, body.strip()
