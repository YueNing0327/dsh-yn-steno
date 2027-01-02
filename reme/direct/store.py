"""ReMe 3.4.1 direct memory store, reading-engine compatible rendering, and ingest coordinator.

Layers cleanly on top of vendored ``steno_direct`` (synced via ``reme.direct.sync_sources``)
without editing vendored source files:

1. Reading-engine target resolution:
   - Superseding operations (``edit``, ``replace``, ``cancel``, ``drop``) emit the parent's
     workspace-relative path in ``supersedes_ids`` and ``five4_target``/``target`` so ReMe's
     real ``twinwake.steno_v3.five4_engine`` & ``due_time_index`` resolve them via ``by_path``.
   - ``drop`` emits ``op: "drop"`` and ``five4_op: "retract"`` so the reading engine properly
     mutes reminders for dropped items while preserving exact five-field ``op``.
2. Prevents ``add`` / ``confirm`` from being mistaken for ``supersedes``:
   - Non-superseding operations (``add``, ``confirm``) NEVER emit ``supersedes_ids``,
     ``five4_target``, or ``target`` in frontmatter (remember ``default.yaml`` projects both
     ``target`` and ``five4_target`` and ``five4_engine`` treats any ``five4_target`` as a
     supersedes edge). They record ``related_target_path`` / ``related_target_id`` and a
     body wikilink instead.
3. Real ReMe 3.4.1 transcript compatibility:
   - Reads and verifies ``session/dialog/*.jsonl`` produced by ReMe 3.4.1 ``AgentScope Msg``
     (naive ISO timestamps with/without microseconds, space-separated timestamps, epoch
     seconds/ms, legacy ID keys ``msg_id``/``message_id``/``messageId``/``uuid``, nested
     ``metadata``/content-block timestamps, wrapped ``message`` envelopes, and mixed content
     blocks while stripping ``tool_result``/``thinking``/``hint``/base64 and blocking
     recalled ``reme-memory`` source laundering).
4. Workspace mutation locking & authorization safety:
   - Serializes concurrent writes (``auto_memory``, ``revoke``, ``retry_pending``,
     ``reextract`` snapshot/swap, ``rollback``) via a re-entrant per-workspace thread +
     cross-process file lock so concurrent mutations never corrupt files or swallow new data.
   - Prevents re-authorizing previously revoked/denied message IDs and rejects future cutoffs.
5. Fail-closed daily index protection & untrusted-mode lockdown.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from itertools import islice
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import frontmatter
import yaml

from ..utils.timezone_utils import resolve_timezone
from ._vendor.steno_direct.ingest import (
    CandidateBank,
    DirectIngestEngine as _VendorDirectIngestEngine,
    DirectMemoryStore as _VendorDirectMemoryStore,
    build_five_field_order_payload,
    validate_and_materialize_actions,
)
from ._vendor.steno_direct.models import (
    CLOSING_OPERATIONS,
    MANAGED_BY,
    MAX_CANDIDATES,
    SCHEMA_VERSION,
    SOURCE_ORIGIN,
    SUPERSEDING_OPERATIONS,
    AuthorizedTurn,
    DirectRecord,
    SourcePointer,
    atomic_write_text,
    canonical_json,
    create_only_write_text,
    digest,
    extract_terms,
    normalize_rel_path,
    now_iso,
    parse_aware_time,
    safe_resolve_under,
    sha_text,
    validate_session_id,
)
from ._vendor.steno_direct.queue import DirectWorkQueue
from ._vendor.steno_model_adapter.errors import ModelAdapterError, redact_secrets

_TIME_ALIASES = (
    "created_at",
    "time",
    "timestamp",
    "time_created",
    "createdAt",
    "timeCreated",
    "created_time",
)
_ID_ALIASES = ("id", "msg_id", "message_id", "messageId", "uuid")
_BLOCKED_SOURCE_KINDS = frozenset({"reme-memory", "recalled_memory", "memory_context", "plugin_context"})
_NON_USER_CONTENT_TYPES = frozenset({"tool_result", "tool_use", "tool_call", "thinking", "hint", "data", "image", "audio", "video"})

# Re-entrant per-workspace thread + cross-process file lock state.
_MUTATION_LOCKS_GUARD = threading.Lock()
_MUTATION_THREAD_LOCKS: dict[str, threading.RLock] = {}
_MUTATION_TLS = threading.local()


def _get_workspace_thread_lock(workspace_key: str) -> threading.RLock:
    with _MUTATION_LOCKS_GUARD:
        lock = _MUTATION_THREAD_LOCKS.get(workspace_key)
        if lock is None:
            lock = threading.RLock()
            _MUTATION_THREAD_LOCKS[workspace_key] = lock
        return lock


@contextmanager
def workspace_mutation_lock(
    workspace_dir: str | Path,
    *,
    metadata_dir: str = "metadata",
    timeout_seconds: float = 15.0,
):
    """Re-entrant in-process + cross-process exclusive lock for direct memory mutations."""
    root = Path(workspace_dir).resolve()
    key = str(root).lower()
    tlock = _get_workspace_thread_lock(key)
    depths: dict[str, int] = getattr(_MUTATION_TLS, "depths", None)
    if depths is None:
        depths = {}
        _MUTATION_TLS.depths = depths

    with tlock:
        depth = depths.get(key, 0)
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return

        lock_path = safe_resolve_under(root, f"{normalize_rel_path(metadata_dir)}/direct_memory/locks/workspace_mutation.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        acquired = False
        deadline = time.monotonic() + max(0.1, float(timeout_seconds))
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        if handle.tell() == 0:
                            handle.write(b"0")
                            handle.flush()
                            handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise BlockingIOError("workspace mutation lock timed out") from exc
                    time.sleep(0.01)

            depths[key] = 1
            try:
                yield
            finally:
                depths[key] = 0
        finally:
            if acquired:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            handle.close()


def _split_jsonl_lines(raw_text: str) -> list[str]:
    """Split JSONL strictly on LF (with optional CR), matching ReMe JsonlFileChunker."""
    if not raw_text:
        return []
    parts = raw_text.split("\n")
    if parts and parts[-1] == "":
        parts = parts[:-1]
    return [p[:-1] if p.endswith("\r") else p for p in parts]


def _parse_message_time(value: Any, *, timezone_name: str | None = None) -> datetime:
    """Parse ISO-8601 (aware or naive, T or space separator) or Unix epoch s/ms into aware datetime."""
    if value is None or isinstance(value, bool):
        raise ValueError("timestamp must be a non-empty ISO-8601 string or epoch number")
    tz = resolve_timezone(timezone_name)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=tz)
        return value
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num) or num <= 0:
            raise ValueError(f"invalid numeric timestamp: {value!r}")
        sec = num / 1000.0 if abs(num) > 1e11 else num
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc).astimezone(tz)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"out-of-range numeric timestamp: {value!r}") from exc
    if not isinstance(value, str):
        raise ValueError(f"unsupported timestamp type: {type(value).__name__}")
    raw = value.strip()
    if not raw:
        raise ValueError("timestamp must be non-empty")
    probe = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    parsed = datetime.fromisoformat(probe)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=tz)
    return parsed


def _coerce_timestamp_with_tz(value: Any, tz_name: str | None) -> Any:
    """Attach workspace timezone to naive ISO or epoch timestamps while preserving explicit offsets."""
    if value is None or isinstance(value, bool):
        return value
    try:
        parsed = _parse_message_time(value, timezone_name=tz_name)
    except ValueError:
        return value
    if isinstance(value, str):
        raw = value.strip()
        probe = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            dt = datetime.fromisoformat(probe)
            if dt.tzinfo is not None and dt.utcoffset() is not None:
                return value
        except ValueError:
            pass
    return parsed.isoformat()


def _unwrap_message_envelope(raw_msg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Support both direct ReMe 3.4.1 Msg objects and wrapped {message: {...}} transcript rows."""
    inner = raw_msg.get("message")
    if not raw_msg.get("role") and isinstance(inner, dict) and inner.get("role"):
        merged = dict(inner)
        for key in (
            *_ID_ALIASES,
            *_TIME_ALIASES,
            "known_at",
            "allowed",
            "authorized",
            "revoked",
            "withdrawn",
            "denied",
            "domain",
            "source",
        ):
            if key not in merged and key in raw_msg:
                merged[key] = raw_msg[key]
        outer_meta = raw_msg.get("metadata") if isinstance(raw_msg.get("metadata"), dict) else {}
        inner_meta = merged.get("metadata") if isinstance(merged.get("metadata"), dict) else {}
        meta = {**outer_meta, **inner_meta}
        return merged, meta
    meta = raw_msg.get("metadata") if isinstance(raw_msg.get("metadata"), dict) else {}
    return raw_msg, meta


def _extract_message_id(msg: dict[str, Any], *, session_id: str, line_no: int | None = None) -> str:
    """Resolve message ID across modern AgentScope Msg and legacy ReMe 3.4.1/CC formats."""
    effective, meta = _unwrap_message_envelope(msg)
    for container in (effective, msg, meta):
        for key in _ID_ALIASES:
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    if line_no is not None:
        return f"{session_id}-L{line_no}"
    return ""


def _extract_message_text_v341(msg: dict[str, Any]) -> str:
    """Extract verbatim user text from ReMe 3.4.1 / AgentScope / DSH message blocks.

    Strictly ignores tool_result, tool_use, tool_call, thinking, hint, and binary/media blocks
    so recalled memories, system hints, or model reasoning never masquerade as user speech.
    """
    effective, _ = _unwrap_message_envelope(msg)
    content = effective.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block.strip():
                    parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype in _NON_USER_CONTENT_TYPES:
                continue
            if btype in {"text", "input_text", "output_text", ""}:
                txt = block.get("text")
                if not isinstance(txt, str) and isinstance(block.get("content"), str):
                    txt = block.get("content")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(effective.get("user"), str):
        return effective["user"]
    if isinstance(effective.get("text"), str):
        return effective["text"]
    return ""


def _extract_message_timestamps(
    msg: dict[str, Any],
    *,
    timezone_name: str | None = None,
) -> tuple[datetime, datetime]:
    """Resolve (spoken_dt, known_dt) across ReMe 3.4.1 Msg, legacy aliases, metadata, and blocks."""
    effective, meta = _unwrap_message_envelope(msg)
    raw_ts: Any = None
    for container in (effective, msg, meta):
        for alias in _TIME_ALIASES:
            val = container.get(alias)
            if val is not None and val != "":
                raw_ts = val
                break
        if raw_ts is not None:
            break

    if raw_ts is None and isinstance(effective.get("content"), list):
        for block in effective["content"]:
            if isinstance(block, dict):
                for alias in _TIME_ALIASES:
                    val = block.get(alias)
                    if val is not None and val != "":
                        raw_ts = val
                        break
            if raw_ts is not None:
                break

    spoken_dt = _parse_message_time(raw_ts, timezone_name=timezone_name)
    raw_known = effective.get("known_at")
    if raw_known is None or raw_known == "":
        raw_known = msg.get("known_at")
    if raw_known is None or raw_known == "":
        raw_known = meta.get("known_at")
    known_dt = (
        _parse_message_time(raw_known, timezone_name=timezone_name)
        if raw_known is not None and raw_known != ""
        else spoken_dt
    )
    if spoken_dt > known_dt:
        raise ValueError("known_at before spoken time")
    return spoken_dt, known_dt


def _is_laundered_source(msg: dict[str, Any]) -> bool:
    """Return True if message provenance indicates recalled memory / plugin context, not user speech."""
    effective, meta = _unwrap_message_envelope(msg)
    for src in (effective.get("source"), msg.get("source"), meta.get("source")):
        if isinstance(src, dict):
            kind = str(src.get("kind") or "").strip().lower()
            if kind in _BLOCKED_SOURCE_KINDS:
                return True
        elif isinstance(src, str) and src.strip().lower() in _BLOCKED_SOURCE_KINDS:
            return True
    return False


def _has_revocation_flag(msg: dict[str, Any]) -> bool:
    effective, meta = _unwrap_message_envelope(msg)
    return bool(
        effective.get("revoked")
        or msg.get("revoked")
        or effective.get("withdrawn")
        or msg.get("withdrawn")
        or effective.get("denied")
        or msg.get("denied")
        or meta.get("revoked")
        or meta.get("withdrawn")
        or meta.get("denied")
    )


def _has_denial_flag(msg: dict[str, Any]) -> bool:
    effective, meta = _unwrap_message_envelope(msg)
    return (
        effective.get("allowed") is False
        or msg.get("allowed") is False
        or effective.get("authorized") is False
        or msg.get("authorized") is False
        or meta.get("allowed") is False
        or meta.get("authorized") is False
    )


def _sanitize_v341_message_for_transcript(
    raw_msg: dict[str, Any],
    *,
    default_time: str | None = None,
    timezone_name: str | None = None,
) -> dict[str, Any]:
    """Normalize and sanitize an incoming conversation message while preserving ReMe 3.4.1 fidelity."""
    if not isinstance(raw_msg, dict):
        raise ValueError("each message must be a JSON object")

    effective, meta = _unwrap_message_envelope(raw_msg)
    role = str(effective.get("role") or "").strip().lower()
    if role not in {"user", "assistant", "system"}:
        raise ValueError(f"unsupported message role: {role!r}")

    try:
        spoken_dt, known_dt = _extract_message_timestamps(raw_msg, timezone_name=timezone_name)
    except ValueError:
        if any(
            (container.get(alias) is not None and container.get(alias) != "")
            for container in (effective, raw_msg, meta)
            for alias in _TIME_ALIASES
        ):
            raise
        spoken_dt = _parse_message_time(default_time or now_iso(), timezone_name=timezone_name)
        known_dt = spoken_dt

    created_at = spoken_dt.isoformat()
    content = effective.get("content")
    if isinstance(content, str):
        sanitized_content: list[dict[str, Any]] = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        sanitized_content = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype in {"tool_result", "thinking", "hint"}:
                continue
            if btype == "data" and isinstance(block.get("source"), dict) and block["source"].get("type") == "base64":
                continue
            sanitized_content.append(dict(block))
    else:
        sanitized_content = []

    msg_id = _extract_message_id(raw_msg, session_id="", line_no=None)
    if not msg_id:
        msg_id = "msg-" + digest([role, created_at, sanitized_content])[:16]

    out: dict[str, Any] = {
        "id": msg_id,
        "role": role,
        "name": str(effective.get("name") or role),
        "content": sanitized_content,
        "created_at": created_at,
    }
    if effective.get("known_at") is not None or raw_msg.get("known_at") is not None or meta.get("known_at") is not None:
        out["known_at"] = known_dt.isoformat()
    if "allowed" in effective:
        out["allowed"] = bool(effective["allowed"])
    if "authorized" in effective:
        out["authorized"] = bool(effective["authorized"])
    if "revoked" in effective:
        out["revoked"] = bool(effective["revoked"])
    if isinstance(effective.get("source"), (dict, str)):
        out["source"] = effective["source"]
    if isinstance(effective.get("domain"), str) and effective["domain"].strip():
        out["domain"] = effective["domain"].strip()
    if meta:
        safe_meta = {
            k: v
            for k, v in meta.items()
            if k in {"known_at", "domain", "allowed", "authorized", "revoked", "withdrawn", "denied", "source"}
        }
        if safe_meta:
            out["metadata"] = safe_meta
    return out


def normalize_incoming_messages(
    raw_messages: list[Any],
    *,
    timezone_name: str | None = None,
) -> list[dict[str, Any]]:
    """Convert raw dict or AgentScope Msg entries into timezone-aware dicts for direct storage."""
    normalized: list[dict[str, Any]] = []
    for item in raw_messages:
        if hasattr(item, "model_dump") and callable(item.model_dump):
            msg = dict(item.model_dump(mode="json"))
        elif isinstance(item, dict):
            msg = dict(item)
        else:
            raise ValueError("each message must be a JSON object or Msg")

        for alias in _TIME_ALIASES:
            if msg.get(alias) is not None:
                msg[alias] = _coerce_timestamp_with_tz(msg[alias], timezone_name)
        if msg.get("known_at") is not None:
            msg["known_at"] = _coerce_timestamp_with_tz(msg["known_at"], timezone_name)
        if isinstance(msg.get("metadata"), dict):
            meta = dict(msg["metadata"])
            for alias in (*_TIME_ALIASES, "known_at"):
                if meta.get(alias) is not None:
                    meta[alias] = _coerce_timestamp_with_tz(meta[alias], timezone_name)
            msg["metadata"] = meta
        normalized.append(msg)
    return normalized


def render_reme_direct_summary_markdown(
    record: DirectRecord,
    *,
    target_note_path: str | None = None,
) -> str:
    """Render a short five-field long-term summary note aligned with ReMe 3.4.1's reading engine.

    Key invariants:
    - Superseding ops (edit/replace/cancel/drop) emit workspace-relative ``target_note_path``
      in ``supersedes_ids``, ``five4_target``, and ``target`` so ``twinwake.steno_v3.five4_engine``
      resolves the predecessor via ``by_path``.
    - Non-superseding ops (add/confirm) NEVER emit ``supersedes_ids``, ``five4_target``, or
      ``target`` in frontmatter so the reading engine never marks their parent as superseded.
      Instead they record ``related_target_path`` / ``related_target_id`` and a body wikilink.
    - ``drop`` maps ``five4_op`` to ``retract`` (while keeping ``op: drop``) so active
      reminder/due engines mute dropped items cleanly.
    """
    op_val = record.op[0]
    target_id = record.target[0]
    is_superseding = op_val in SUPERSEDING_OPERATIONS
    five4_op_val = "retract" if op_val == "drop" else op_val
    norm_target_path = normalize_rel_path(target_note_path) if target_note_path else None
    src_dicts = [p.to_dict() for p in record.src]

    meta: dict[str, Any] = {
        "name": Path(record.note_path).stem,
        "description": record.text,
        "schema_version": SCHEMA_VERSION,
        "record_id": record.record_id,
        "managed_by": MANAGED_BY,
        "source_origin": SOURCE_ORIGIN,
        "item": record.item,
        "five4_item": record.item,
        "op": op_val,
        "five4_op": five4_op_val,
        "status": record.status,
        "known_at": record.known_at,
        "timestamp": record.timestamp,
        "session_id": record.session_id,
        "domain": record.domain,
        "publish_seq": record.publish_seq,
        "revoked": record.revoked,
        "src": src_dicts,
        "request_sha256": record.request_sha256,
    }

    if target_id is not None:
        if is_superseding:
            resolved_ref = norm_target_path or target_id
            meta["target"] = resolved_ref
            meta["five4_target"] = resolved_ref
            meta["supersedes_ids"] = [resolved_ref]
            meta["target_record_id"] = target_id
        else:
            # Non-superseding operations (add / confirm): NEVER emit target / five4_target /
            # supersedes_ids into frontmatter, preventing false supersession in five4_engine.
            meta["related_target_id"] = target_id
            if norm_target_path:
                meta["related_target_path"] = norm_target_path

    if record.entities:
        meta["entities"] = list(record.entities)
    if record.ev:
        meta["ev"] = record.ev
    if record.due:
        meta["due"] = dict(record.due)
    if record.fc:
        meta["fc"] = record.fc
    if record.ot:
        meta["ot"] = list(record.ot)

    lines = [
        f"# {record.item}",
        "",
        record.text,
        "",
        f"- op: `{op_val}`",
        f"- known_at: `{record.known_at}`",
    ]
    if target_id is not None:
        link_label = "target" if is_superseding else "related"
        if norm_target_path:
            lines.append(f"- {link_label}: [[{norm_target_path}]] (`{target_id}`)")
        else:
            lines.append(f"- {link_label}: `{target_id}`")
    for ptr in record.src:
        lines.append(f"- src: [[{ptr.path}]]#L{ptr.line} (`{ptr.msg_id}`, sha256:`{ptr.sha256[:12]}`)")

    body = "\n".join(lines) + "\n"
    post = frontmatter.Post(body, **meta)
    rendered = frontmatter.dumps(post)
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


class RemeDirectMemoryStore(_VendorDirectMemoryStore):
    """ReMe 3.4.1 direct memory store with reading-engine compatibility, 3.4.1 transcript parsing, and mutation locks."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        space_id: str = "default",
        session_dir: str = "session",
        daily_dir: str = "daily",
        digest_dir: str = "digest",
        metadata_dir: str = "metadata",
        direct_subdir: str = "direct",
        timezone_name: str | None = None,
    ) -> None:
        super().__init__(
            workspace_dir,
            space_id=space_id,
            session_dir=session_dir,
            daily_dir=daily_dir,
            digest_dir=digest_dir,
            metadata_dir=metadata_dir,
            direct_subdir=direct_subdir,
        )
        self.timezone_name = timezone_name

    def mutation_lock(self, *, timeout_seconds: float = 15.0):
        return workspace_mutation_lock(
            self.workspace_dir,
            metadata_dir=self.metadata_dir,
            timeout_seconds=timeout_seconds,
        )

    def save_policy(self, policy: dict[str, Any]) -> None:
        with self.mutation_lock():
            super().save_policy(policy)

    def save_verbatim_messages(
        self,
        session_id: str,
        raw_messages: list[dict[str, Any]],
        *,
        default_time: str | None = None,
    ) -> dict[str, Any]:
        """Persist original conversation messages verbatim with lock protection and anti-tamper auth preservation."""
        sid = validate_session_id(session_id)
        rel = self.session_rel_path(sid)
        with self.mutation_lock():
            target = safe_resolve_under(self.workspace_dir, rel)
            target.parent.mkdir(parents=True, exist_ok=True)

            existing: list[dict[str, Any]] = []
            if target.is_file():
                for line in _split_jsonl_lines(target.read_text(encoding="utf-8")):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            existing.append(obj)
                    except ValueError:
                        continue

            sanitized_new = [
                _sanitize_v341_message_for_transcript(
                    m,
                    default_time=default_time,
                    timezone_name=self.timezone_name,
                )
                for m in raw_messages
            ]

            by_id: dict[str, dict[str, Any]] = {}
            for line_no, item in enumerate(existing, start=1):
                mid = _extract_message_id(item, session_id=sid, line_no=line_no)
                by_id[mid] = item

            for item in sanitized_new:
                mid = item["id"]
                prev = by_id.get(mid)
                if prev is not None:
                    # Never allow a client to weaken existing revocation/denial flags or rewrite a
                    # previously denied/revoked message ID into an authorized turn!
                    if _has_revocation_flag(prev) or _has_denial_flag(prev) or _is_laundered_source(prev):
                        preserved = dict(prev)
                        if _has_revocation_flag(item):
                            preserved["revoked"] = True
                        if _has_denial_flag(item):
                            preserved["allowed"] = False
                        by_id[mid] = preserved
                        continue
                by_id[mid] = item

            def _sort_key(entry: tuple[str, dict[str, Any]]) -> tuple[str, str]:
                mid, obj = entry
                try:
                    spoken_dt, _ = _extract_message_timestamps(obj, timezone_name=self.timezone_name)
                    return (spoken_dt.astimezone(timezone.utc).isoformat(), mid)
                except ValueError:
                    return (str(obj.get("created_at") or ""), mid)

            merged = [obj for _, obj in sorted(by_id.items(), key=_sort_key)]
            can_append = 0 < len(existing) <= len(merged) and all(
                canonical_json(merged[i]) == canonical_json(existing[i]) for i in range(len(existing))
            )

            if can_append:
                appended = merged[len(existing) :]
                if appended:
                    with target.open("a", encoding="utf-8", newline="\n") as handle:
                        for item in appended:
                            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                appended_count = len(appended)
            else:
                content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in merged)
                atomic_write_text(target, content)
                appended_count = len(sanitized_new)

            return {
                "session_id": sid,
                "path": rel,
                "total_messages": len(merged),
                "appended_messages": appended_count,
            }

    def scan_authorized_turns(
        self,
        *,
        include_sessions: list[str] | None = None,
        cutoff_time: str | datetime | None = None,
        extra_revoked_ids: set[str] | None = None,
        domain: str = "default",
    ) -> tuple[list[AuthorizedTurn], dict[str, int]]:
        """Read authorized verbatim user turns across real ReMe 3.4.1 session/dialog/*.jsonl transcripts."""
        dialog_root = safe_resolve_under(self.workspace_dir, f"{self.session_dir}/dialog")
        policy = self.load_policy()
        extra_revoked = set(extra_revoked_ids or ())
        now_dt = parse_aware_time(now_iso())
        if cutoff_time is not None:
            cutoff_dt = _parse_message_time(cutoff_time, timezone_name=self.timezone_name)
            if cutoff_dt > now_dt:
                raise ValueError("cutoff_time cannot be in the future")
        else:
            cutoff_dt = now_dt
        allowed_sessions = {validate_session_id(s) for s in include_sessions} if include_sessions else None

        stats = {
            "sessionFiles": 0,
            "authorizedTurns": 0,
            "skippedAssistantTurns": 0,
            "revokedTurns": 0,
            "unauthorizedOrInvalidTurns": 0,
            "futureTurns": 0,
        }
        raw_turns: list[tuple[datetime, datetime, str, int, AuthorizedTurn]] = []

        if not dialog_root.is_dir():
            return [], stats

        files = sorted(
            p for p in dialog_root.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".jsonl"
        )
        for file_path in files:
            session_id = file_path.stem
            if allowed_sessions is not None and session_id not in allowed_sessions:
                continue
            try:
                validate_session_id(session_id)
            except ValueError:
                continue
            stats["sessionFiles"] += 1
            rel_path = normalize_rel_path(f"{self.session_dir}/dialog/{file_path.name}")
            lines = _split_jsonl_lines(file_path.read_text(encoding="utf-8"))
            for line_no, raw_line in enumerate(lines, start=1):
                if not raw_line.strip():
                    continue
                try:
                    msg = json.loads(raw_line)
                    if not isinstance(msg, dict):
                        raise ValueError("not an object")
                except ValueError:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                effective, meta = _unwrap_message_envelope(msg)
                role = str(effective.get("role") or "").strip().lower()
                if role != "user":
                    stats["skippedAssistantTurns"] += 1
                    continue

                if _is_laundered_source(msg):
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                msg_id = _extract_message_id(msg, session_id=session_id, line_no=line_no)

                is_revoked = (
                    self.is_turn_revoked(session_id, msg_id, policy)
                    or msg_id in extra_revoked
                    or f"{session_id}:{msg_id}" in extra_revoked
                    or session_id in extra_revoked
                    or _has_revocation_flag(msg)
                )
                if is_revoked:
                    stats["revokedTurns"] += 1
                    continue

                if _has_denial_flag(msg):
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                text = _extract_message_text_v341(msg).strip()
                if not text:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                try:
                    spoken_dt, known_dt = _extract_message_timestamps(msg, timezone_name=self.timezone_name)
                except ValueError:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                if spoken_dt > cutoff_dt or known_dt > cutoff_dt:
                    stats["futureTurns"] += 1
                    continue

                turn_domain = str(effective.get("domain") or msg.get("domain") or meta.get("domain") or domain)
                spoken_iso = spoken_dt.isoformat()
                known_iso = known_dt.isoformat()
                turn_sha = sha_text(f"{session_id}|{line_no}|{msg_id}|{spoken_iso}|{text}")
                turn_obj = AuthorizedTurn(
                    turn_seq=0,
                    session_id=session_id,
                    msg_id=msg_id,
                    path=rel_path,
                    line=line_no,
                    time=spoken_iso,
                    known_at=known_iso,
                    user=text,
                    sha256=turn_sha,
                    domain=turn_domain,
                    allowed=True,
                )
                raw_turns.append((known_dt, spoken_dt, session_id, line_no, turn_obj))

        raw_turns.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
        ordered: list[AuthorizedTurn] = []
        for seq, (_, _, _, _, t) in enumerate(raw_turns, start=1):
            ordered.append(
                AuthorizedTurn(
                    turn_seq=seq,
                    session_id=t.session_id,
                    msg_id=t.msg_id,
                    path=t.path,
                    line=t.line,
                    time=t.time,
                    known_at=t.known_at,
                    user=t.user,
                    sha256=t.sha256,
                    domain=t.domain,
                    allowed=t.allowed,
                )
            )
        stats["authorizedTurns"] = len(ordered)
        return ordered, stats

    def verify_source_pointer(self, pointer: SourcePointer) -> bool:
        """Verify that a summary's src pointer matches the exact verbatim line on disk (3.4.1 compatible)."""
        try:
            target = safe_resolve_under(self.workspace_dir, pointer.path)
        except (ValueError, PermissionError):
            return False
        if not target.is_file():
            return False
        lines = _split_jsonl_lines(target.read_text(encoding="utf-8"))
        if pointer.line < 1 or pointer.line > len(lines):
            return False
        try:
            msg = json.loads(lines[pointer.line - 1])
        except ValueError:
            return False
        if not isinstance(msg, dict):
            return False
        effective, _ = _unwrap_message_envelope(msg)
        if str(effective.get("role") or "").strip().lower() != "user":
            return False
        if _is_laundered_source(msg) or _has_denial_flag(msg) or _has_revocation_flag(msg):
            return False
        msg_id = _extract_message_id(msg, session_id=pointer.session_id, line_no=pointer.line)
        if msg_id != pointer.msg_id:
            return False
        try:
            spoken_dt, _ = _extract_message_timestamps(msg, timezone_name=self.timezone_name)
        except ValueError:
            return False
        text = _extract_message_text_v341(msg).strip()
        if not text:
            return False
        expected_sha = sha_text(f"{pointer.session_id}|{pointer.line}|{msg_id}|{spoken_dt.isoformat()}|{text}")
        return expected_sha == pointer.sha256

    @staticmethod
    def source_turn_identity(
        turn_or_ptr: AuthorizedTurn | SourcePointer | dict[str, Any],
    ) -> tuple[str, str, int, str, str]:
        """Exact verbatim source identity for deduplication (never merges distinct repeated utterances)."""
        if isinstance(turn_or_ptr, dict):
            return (
                str(turn_or_ptr["session_id"]),
                normalize_rel_path(str(turn_or_ptr["path"])),
                int(turn_or_ptr["line"]),
                str(turn_or_ptr["msg_id"]),
                str(turn_or_ptr["sha256"]),
            )
        return (
            turn_or_ptr.session_id,
            normalize_rel_path(turn_or_ptr.path),
            int(turn_or_ptr.line),
            turn_or_ptr.msg_id,
            turn_or_ptr.sha256,
        )

    def committed_source_identities(self) -> set[tuple[str, str, int, str, str]]:
        """Return exact source-pointer identities already committed in relations.json (including noop records)."""
        identities: set[tuple[str, str, int, str, str]] = set()
        for rec in self.load_records():
            for ptr in rec.src:
                identities.add(self.source_turn_identity(ptr))
        return identities

    def commit_records(
        self,
        records: list[DirectRecord],
        *,
        update_daily_index: bool = True,
    ) -> dict[str, Any]:
        """Persist validated DirectRecords using reading-engine-compatible frontmatter under mutation lock."""
        with self.mutation_lock():
            self.ensure_dirs()
            ledger = self.load_relations()
            existing_by_id: dict[str, dict[str, Any]] = {r["record_id"]: r for r in ledger["records"]}
            created_paths: list[str] = []
            superseded_targets: list[str] = []
            touched_days: set[str] = set()

            for rec in records:
                if rec.record_id in existing_by_id:
                    continue
                op_val = rec.op[0]
                target_id = rec.target[0]
                target_path = (
                    str(existing_by_id[target_id]["note_path"])
                    if target_id and target_id in existing_by_id and existing_by_id[target_id].get("note_path")
                    else None
                )

                # Only persist durable markdown note for substantive operations (skip 'none' noop).
                if op_val != "none":
                    abs_note = safe_resolve_under(self.workspace_dir, rec.note_path)
                    rendered = render_reme_direct_summary_markdown(rec, target_note_path=target_path)
                    create_only_write_text(abs_note, rendered)
                    created_paths.append(rec.note_path)
                    touched_days.add(parse_aware_time(rec.known_at).date().isoformat())

                # Update program-maintained state ONLY on superseded targets (never for add/confirm!).
                if op_val in CLOSING_OPERATIONS and target_id is not None and target_id in existing_by_id:
                    new_target_status = (
                        "superseded"
                        if op_val in {"edit", "replace"}
                        else ("cancelled" if op_val == "cancel" else "dropped")
                    )
                    existing_by_id[target_id]["status"] = new_target_status
                    ledger["closed_targets"][target_id] = {
                        "closed_by": rec.record_id,
                        "op": op_val,
                        "closed_at": rec.known_at,
                    }
                    superseded_targets.append(target_id)
                    self._update_summary_frontmatter_status(
                        existing_by_id[target_id]["note_path"],
                        status=new_target_status,
                    )

                rec_dict = rec.to_dict()
                if target_path:
                    rec_dict["target_note_path"] = target_path
                if op_val in SUPERSEDING_OPERATIONS and target_path:
                    rec_dict["supersedes_paths"] = [target_path]
                ledger["records"].append(rec_dict)
                existing_by_id[rec.record_id] = rec_dict

            self.save_relations(ledger)

            daily_updates: list[dict[str, Any]] = []
            if update_daily_index and touched_days:
                for day in sorted(touched_days):
                    daily_updates.append(self.refresh_daily_index_long_term_only(day))

            return {
                "committed_count": len(records),
                "created_paths": created_paths,
                "superseded_targets": superseded_targets,
                "daily_updates": daily_updates,
            }

    def propagate_revocations(self, *, update_daily_index: bool = True) -> dict[str, Any]:
        with self.mutation_lock():
            return super().propagate_revocations(update_daily_index=update_daily_index)

    def refresh_daily_index_long_term_only(self, day: str) -> dict[str, Any]:
        """Refresh daily/<YYYY-MM-DD>.md pointing ONLY to long-term summaries; fail-closed on unreadable file."""
        datetime.strptime(day, "%Y-%m-%d")
        index_rel = normalize_rel_path(f"{self.daily_dir}/{day}.md")
        with self.mutation_lock():
            index_abs = safe_resolve_under(self.workspace_dir, index_rel)
            if index_abs.is_file():
                try:
                    existing_text = index_abs.read_text(encoding="utf-8")
                    frontmatter.loads(existing_text)
                except (UnicodeError, ValueError, TypeError, yaml.YAMLError, OSError) as exc:
                    reason = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
                    return {
                        "date": day,
                        "path": index_rel,
                        "count": 0,
                        "created": False,
                        "changed": False,
                        "error": f"daily index is unreadable: {reason}",
                    }
            return super().refresh_daily_index_long_term_only(day)


class LockedDirectWorkQueue(DirectWorkQueue):
    """DirectWorkQueue subclass that acquires workspace_mutation_lock on all mutating queue operations."""

    def __init__(self, store: RemeDirectMemoryStore) -> None:
        super().__init__(store)
        self.store: RemeDirectMemoryStore = store

    def enqueue_turn(
        self,
        turn: AuthorizedTurn,
        prior: dict[str, DirectRecord],
        *,
        domain: str = "default",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        with self.store.mutation_lock():
            return super().enqueue_turn(turn, prior, domain=domain, request_id=request_id)

    def submit_receipt(
        self,
        order_id: str,
        response_payload: Any,
        *,
        correction: bool = False,
        update_daily_index: bool = True,
        source_mode: str = "model",
    ) -> dict[str, Any]:
        with self.store.mutation_lock():
            return super().submit_receipt(
                order_id,
                response_payload,
                correction=correction,
                update_daily_index=update_daily_index,
                source_mode=source_mode,
            )

    def mark_revoked_orders(self) -> list[str]:
        with self.store.mutation_lock():
            return super().mark_revoked_orders()

    def is_source_accepted(
        self,
        turn: AuthorizedTurn,
        *,
        committed_sources: set[tuple[str, str, int, str, str]] | None = None,
    ) -> bool:
        """Return True iff this exact verbatim source turn (session, path, line, msg_id, sha256) was already accepted."""
        target_ident = self.store.source_turn_identity(turn)
        with self.store.mutation_lock():
            known = committed_sources if committed_sources is not None else self.store.committed_source_identities()
            if target_ident in known:
                return True
            index = self._load_index()
            for order_id, row in index["orders"].items():
                if row.get("status") != "accepted":
                    continue
                if row.get("session_id") != turn.session_id or row.get("msg_id") != turn.msg_id:
                    continue
                order = self.get_order(order_id)
                if order is None or not isinstance(order.get("turn"), dict):
                    continue
                try:
                    if self.store.source_turn_identity(order["turn"]) == target_ident:
                        return True
                except (KeyError, TypeError, ValueError):
                    continue
            return False

    def supersede_pending_for_source(
        self,
        turn_identity: tuple[str, str, int, str, str],
        *,
        keep_order_id: str | None = None,
        reason: str = "superseded by newer order",
    ) -> list[str]:
        """Mark stale pending orders for the exact same source turn as superseded so they cannot re-run later."""
        session_id, _, _, msg_id, _ = turn_identity
        superseded: list[str] = []
        with self.store.mutation_lock():
            index = self._load_index()
            for order_id, row in list(index["orders"].items()):
                if order_id == keep_order_id or row.get("status") != "pending":
                    continue
                if row.get("session_id") != session_id or row.get("msg_id") != msg_id:
                    continue
                order = self.get_order(order_id)
                if order is None or not isinstance(order.get("turn"), dict):
                    continue
                try:
                    if self.store.source_turn_identity(order["turn"]) == turn_identity:
                        self._mark_order_status(order, "superseded", error=reason)
                        superseded.append(order_id)
                except (KeyError, TypeError, ValueError):
                    continue
            return superseded


def _resolve_live_batch_size(mode: str, extractor: Any) -> int:
    """Return merged live extraction batch size (enabled when STENO_LIVE_BATCH_SIZE > 1 on AUTO_MEMORY)."""
    if mode not in {"auto", "model", "llm"} or not callable(extractor):
        return 1
    purpose = getattr(extractor, "purpose", None)
    purpose_val = getattr(purpose, "value", purpose)
    if purpose_val != "auto_memory":
        return 1
    raw = os.getenv("STENO_LIVE_BATCH_SIZE", "1").strip()
    if not raw or raw.lower() in {"0", "off", "false", "no"}:
        return 1
    if raw.isascii() and raw.isdecimal():
        return max(1, min(int(raw), 16))
    return 1


def _chunk_live_turns(turns: list[AuthorizedTurn], batch_size: int) -> list[list[AuthorizedTurn]]:
    """Split turns into consecutive monotonic chunks of at most ``batch_size``."""
    chunks: list[list[AuthorizedTurn]] = []
    current: list[AuthorizedTurn] = []
    for turn in turns:
        if current:
            prev = current[-1]
            if (
                len(current) >= batch_size
                or prev.session_id != turn.session_id
                or parse_aware_time(prev.known_at) > parse_aware_time(turn.known_at)
            ):
                chunks.append(current)
                current = []
        current.append(turn)
    if current:
        chunks.append(current)
    return chunks


def _select_batch_prior(bank: CandidateBank, batch: list[AuthorizedTurn]) -> dict[str, DirectRecord]:
    """Select up to MAX_CANDIDATES prior records using lexical overlap across all turns in the batch."""
    first = batch[0]
    clock = parse_aware_time(batch[-1].known_at)

    def eligible(k: int) -> bool:
        old, known = bank.notes[k]
        if old.revoked or old.status == "revoked":
            return False
        closure = bank.closed.get(old.record_id)
        seq_ok = (old.session_id != first.session_id) or (old.publish_seq < first.turn_seq)
        return (closure is None or closure > clock) and known <= clock and seq_ok

    relevance: Counter[int] = Counter()
    batch_tokens = set(extract_terms("\n".join(t.user for t in batch)))
    for token in batch_tokens:
        for k in bank.index.get(token, ()):
            if eligible(k):
                relevance[k] += 1
    lexical = sorted(relevance, key=lambda k: (-relevance[k], -k))
    recent = (k for k in reversed(range(len(bank.notes))) if k not in relevance and eligible(k))
    selected = lexical[:MAX_CANDIDATES]
    selected.extend(islice(recent, MAX_CANDIDATES - len(selected)))
    return {f"p{i}": bank.notes[k][0] for i, k in enumerate(selected, 1)}


def _build_live_batch_order(
    batch: list[AuthorizedTurn],
    prior: dict[str, DirectRecord],
    *,
    domain: str,
    request_id: str | None,
) -> dict[str, Any]:
    """Build one merged five-field extraction order covering multiple consecutive turns."""
    first = batch[0]
    built = build_five_field_order_payload(first, prior, domain=domain)
    batch_turns = [["u", t.time, t.user] for t in batch]
    built["authority"]["sources"] = [t.pointer.to_dict() for t in batch]
    batch_sha = digest([built["payload"], built["authority"], batch_turns])
    return {
        "order_id": f"mb_{batch_sha[:24]}",
        "request_sha256": batch_sha,
        "request_id": request_id,
        "domain": domain,
        "turn": first.to_dict(),
        "prior": {alias: rec.to_dict() for alias, rec in prior.items()},
        "payload": built["payload"],
        "authority": built["authority"],
        "batch_turns": batch_turns,
        "live_batch": True,
    }


def _materialize_live_batch(
    store: _VendorDirectMemoryStore,
    batch: list[AuthorizedTurn],
    prior: dict[str, DirectRecord],
    batch_sha: str,
    raw_reply: Any,
    *,
    domain: str,
) -> list[DirectRecord]:
    """Validate and materialize all per-turn action groups from one merged batch response."""
    if not isinstance(raw_reply, list) or len(raw_reply) != len(batch):
        raise ValueError(
            f"invalid live batch action groups: expected {len(batch)}, got {type(raw_reply).__name__}"
        )
    records: list[DirectRecord] = []
    closed_targets: set[str] = set()
    end_turn = batch[-1]
    for turn, actions in zip(batch, raw_reply):
        if not store.verify_source_pointer(turn.pointer):
            raise ValueError(f"invalid source pointer for batch turn {turn.turn_key}")
        validated = validate_and_materialize_actions(
            turn=turn,
            prior=prior,
            request_sha256=digest([batch_sha, turn.sha256, turn.turn_seq]),
            raw_items=actions,
            known_at=end_turn.known_at,
            domain=domain,
            digest_dir=store.digest_dir,
            direct_subdir=store.direct_subdir,
        )
        for rec in validated:
            if rec.op[0] in CLOSING_OPERATIONS and rec.target[0] is not None:
                if rec.target[0] in closed_targets:
                    raise ValueError(f"duplicate closed target in live batch: {rec.target[0]!r}")
                closed_targets.add(rec.target[0])
            records.append(replace(rec, publish_seq=end_turn.turn_seq))
    return records


class RemeDirectIngestEngine(_VendorDirectIngestEngine):
    """Model-aware ingest engine that locks down untrusted inputs and retains recoverable pending orders."""

    def __init__(
        self,
        store: RemeDirectMemoryStore,
        queue: DirectWorkQueue,
        *,
        allow_untrusted_modes: bool = False,
    ) -> None:
        super().__init__(store, queue)
        self.store: RemeDirectMemoryStore = store
        self.queue: DirectWorkQueue = queue
        self.allow_untrusted_modes = bool(allow_untrusted_modes)

    def ingest_messages(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        request_id: str | None = None,
        mode: str = "auto",
        receipts: dict[str, Any] | list[Any] | None = None,
        extractor: Any = None,
        update_daily_index: bool = True,
        domain: str = "default",
        revoked_ids: list[str] | None = None,
        cutoff_time: str | None = None,
        allow_real_model: bool = False,
        timezone_name: str | None = None,
    ) -> dict[str, Any]:
        """Save verbatim transcript, enqueue orders, and run authorized model when requested.

        Security invariants:
        - By default (``allow_untrusted_modes=False``), ``synthetic`` and ``extractor`` modes
          and caller-supplied ``receipts`` are forbidden.
        - ``cutoff_time`` in the future is rejected fail-closed.
        - In model-driven modes (``auto``/``model``/``llm``), any remaining pending order or
          extraction error returns ``ok=False``, ``completed_extraction=False`` (never fake success).
        """
        if mode in {"synthetic", "extractor"} and not self.allow_untrusted_modes:
            raise PermissionError(f"FORBIDDEN_MODE: mode {mode!r} is disabled on public API")
        if receipts is not None and not self.allow_untrusted_modes:
            raise PermissionError("FORBIDDEN_PARAMETER: client-supplied receipts are disabled on public API")
        if mode not in {"auto", "model", "llm", "queue_only", "synthetic", "extractor"}:
            raise ValueError(f"unsupported ingest mode: {mode!r}")

        self.store.ensure_dirs()
        sid = validate_session_id(session_id)
        eff_tz = timezone_name if timezone_name is not None else self.store.timezone_name
        normalized_messages = normalize_incoming_messages(messages, timezone_name=eff_tz)

        # Validate cutoff_time fail-closed before saving/scanning.
        if cutoff_time is not None:
            cutoff_dt = _parse_message_time(cutoff_time, timezone_name=eff_tz)
            if cutoff_dt > parse_aware_time(now_iso()):
                raise ValueError("cutoff_time cannot be in the future")

        # 1. Persist original conversation faithfully under workspace mutation lock.
        saved = self.store.save_verbatim_messages(sid, normalized_messages)

        # 2. Apply request-scoped and inline-message revocations (never mutating transcript).
        effective_revoked: list[str] = [str(rid) for rid in (revoked_ids or ()) if str(rid).strip()]
        for idx, msg in enumerate(normalized_messages, start=1):
            if _has_revocation_flag(msg):
                inline_mid = _extract_message_id(msg, session_id=sid, line_no=idx)
                effective_revoked.append(f"{sid}:{inline_mid}")
        revoked_records: list[str] = []
        revocation_daily_updates: list[dict[str, Any]] = []
        if effective_revoked:
            with self.store.mutation_lock():
                pol = self.store.load_policy()
                for rid in effective_revoked:
                    if ":" in rid:
                        pol["revoked_turn_keys"].append(rid)
                    else:
                        pol["revoked_msg_ids"].append(rid)
                self.store.save_policy(pol)
                prop = self.store.propagate_revocations(update_daily_index=update_daily_index)
                revoked_records = list(prop.get("revoked_records") or [])
                revocation_daily_updates = list(prop.get("daily_updates") or [])
                self.queue.mark_revoked_orders()

        # 3. Scan authorized user turns chronologically.
        turns, scan_stats = self.store.scan_authorized_turns(
            include_sessions=[sid],
            cutoff_time=cutoff_time,
            domain=domain,
        )

        # 4. Pre-check model availability for model-driven modes so pending orders are enqueued
        #    cleanly even when no model is configured (fail-closed + recoverable).
        precheck_error: dict[str, Any] | None = None
        if mode in {"auto", "model", "llm"}:
            if extractor is None:
                precheck_error = {
                    "errorCode": "MODEL_UNCONFIGURED",
                    "error": "No authorized extraction model is configured; verbatim transcript and pending orders retained for recovery",
                    "model": None,
                }
            elif hasattr(extractor, "resolve") and callable(extractor.resolve):
                resolution = extractor.resolve(session_id=sid)
                if not resolution.available:
                    precheck_error = {
                        "errorCode": resolution.error_code or "MODEL_UNCONFIGURED",
                        "error": resolution.reason,
                        "model": resolution.to_public_dict(),
                    }
                elif resolution.is_remote and not allow_real_model:
                    precheck_error = {
                        "errorCode": "REMOTE_MODEL_DISABLED",
                        "error": "Remote model execution is disabled by default; pending orders retained for recovery",
                        "model": resolution.to_public_dict(),
                    }

        enqueued_orders: list[dict[str, Any]] = []
        pending_orders: list[dict[str, Any]] = []
        committed_records: list[dict[str, Any]] = []
        created_paths: list[str] = []
        skipped_existing = 0
        runtime_error: dict[str, Any] | None = None

        with self.store.mutation_lock():
            committed_sources = self.store.committed_source_identities()

        live_batch_size = _resolve_live_batch_size(mode, extractor)
        todo_turns: list[AuthorizedTurn] = []
        for turn in turns:
            turn_ident = self.store.source_turn_identity(turn)
            with self.store.mutation_lock():
                already_done = turn_ident in committed_sources
                if not already_done and hasattr(self.queue, "is_source_accepted"):
                    already_done = self.queue.is_source_accepted(turn, committed_sources=committed_sources)
                if already_done:
                    committed_sources.add(turn_ident)
                    if hasattr(self.queue, "supersede_pending_for_source"):
                        self.queue.supersede_pending_for_source(
                            turn_ident,
                            reason="source turn already accepted",
                        )
                    skipped_existing += 1
                    continue
            todo_turns.append(turn)

        def _process_single_turn(turn: AuthorizedTurn, orig_idx: int) -> None:
            nonlocal skipped_existing, runtime_error
            turn_ident = self.store.source_turn_identity(turn)
            with self.store.mutation_lock():
                if turn_ident in committed_sources:
                    skipped_existing += 1
                    return
                bank = self.store.build_candidate_bank()
                prior = bank.prior(turn, parse_aware_time(turn.known_at))
                order = self.queue.enqueue_turn(turn, prior, domain=domain, request_id=request_id)
                if hasattr(self.queue, "supersede_pending_for_source"):
                    self.queue.supersede_pending_for_source(
                        turn_ident,
                        keep_order_id=str(order["order_id"]),
                        reason=f"re-queued as {order['order_id']}",
                    )
            if order["already_accepted"]:
                committed_sources.add(turn_ident)
                skipped_existing += 1
                return

            summary_item = {
                "order_id": order["order_id"],
                "request_sha256": order["request_sha256"],
                "turn_key": turn.turn_key,
                "status": order["status"],
            }
            enqueued_orders.append(summary_item)

            if mode == "queue_only" or precheck_error is not None or runtime_error is not None:
                pending_orders.append(summary_item)
                return

            raw_reply = None
            if mode == "synthetic":
                if isinstance(receipts, dict):
                    raw_reply = (
                        receipts.get(turn.msg_id)
                        or receipts.get(turn.turn_key)
                        or receipts.get(order["order_id"])
                    )
                elif isinstance(receipts, list) and orig_idx < len(receipts):
                    raw_reply = receipts[orig_idx]
            elif callable(extractor):
                try:
                    raw_reply = extractor(order)
                except ModelAdapterError as exc:
                    runtime_error = {
                        "errorCode": exc.error_code,
                        "error": str(exc),
                        "details": exc.details,
                    }
                    pending_orders.append(summary_item)
                    return
                except Exception as exc:
                    runtime_error = {
                        "errorCode": "MODEL_CALL_FAILED",
                        "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
                        "details": {},
                    }
                    pending_orders.append(summary_item)
                    return

            if raw_reply is not None:
                res = self.queue.submit_receipt(
                    order["order_id"],
                    raw_reply,
                    update_daily_index=update_daily_index,
                    source_mode=mode,
                )
                if not res["ok"]:
                    runtime_error = {
                        "errorCode": res.get("errorCode") or "RECEIPT_REJECTED",
                        "error": str(res.get("error") or "receipt rejected"),
                        "details": {"order_id": order["order_id"]},
                    }
                    pending_orders.append({**summary_item, "status": res.get("status", "rejected")})
                    return
                committed_sources.add(turn_ident)
                if hasattr(self.queue, "supersede_pending_for_source"):
                    self.queue.supersede_pending_for_source(
                        turn_ident,
                        keep_order_id=str(order["order_id"]),
                        reason=f"source turn accepted via {order['order_id']}",
                    )
                committed_records.extend(res["committed"])
                created_paths.extend(res.get("created_paths") or [])
            else:
                runtime_error = runtime_error or {
                    "errorCode": "EXTRACTION_INCOMPLETE",
                    "error": f"model returned empty extraction result for order {order['order_id']}",
                    "details": {"order_id": order["order_id"]},
                }
                pending_orders.append(summary_item)

        if live_batch_size > 1 and precheck_error is None and len(todo_turns) > 1:
            turn_index = {t.turn_key: i for i, t in enumerate(turns)}
            for batch in _chunk_live_turns(todo_turns, live_batch_size):
                if len(batch) == 1 or runtime_error is not None:
                    for turn in batch:
                        _process_single_turn(turn, turn_index.get(turn.turn_key, 0))
                    continue

                with self.store.mutation_lock():
                    bank = self.store.build_candidate_bank()
                    prior = _select_batch_prior(bank, batch)
                batch_order = _build_live_batch_order(
                    batch,
                    prior,
                    domain=domain,
                    request_id=request_id,
                )
                batch_id = batch_order["order_id"]
                batch_sha = batch_order["request_sha256"]
                try:
                    raw_batch_reply = extractor(batch_order)
                    records = _materialize_live_batch(
                        self.store,
                        batch,
                        prior,
                        batch_sha,
                        raw_batch_reply,
                        domain=domain,
                    )
                except ModelAdapterError as exc:
                    runtime_error = {
                        "errorCode": exc.error_code,
                        "error": str(exc),
                        "details": exc.details,
                    }
                    for turn in batch:
                        _process_single_turn(turn, turn_index.get(turn.turn_key, 0))
                    continue
                except Exception as exc:
                    runtime_error = {
                        "errorCode": "MODEL_CALL_FAILED",
                        "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
                        "details": {"order_id": batch_id},
                    }
                    for turn in batch:
                        _process_single_turn(turn, turn_index.get(turn.turn_key, 0))
                    continue

                with self.store.mutation_lock():
                    commit_res = self.store.commit_records(
                        records,
                        update_daily_index=update_daily_index,
                    )
                    for turn in batch:
                        turn_ident = self.store.source_turn_identity(turn)
                        committed_sources.add(turn_ident)
                        if hasattr(self.queue, "supersede_pending_for_source"):
                            self.queue.supersede_pending_for_source(
                                turn_ident,
                                reason=f"source turn accepted via {batch_id}",
                            )
                enqueued_orders.append(
                    {
                        "order_id": batch_id,
                        "request_sha256": batch_sha,
                        "turn_key": batch[-1].turn_key,
                        "batch_size": len(batch),
                        "turn_keys": [t.turn_key for t in batch],
                        "status": "accepted",
                    }
                )
                committed_records.extend(r.to_dict() for r in records)
                created_paths.extend(commit_res.get("created_paths") or [])
        else:
            turn_index = {t.turn_key: i for i, t in enumerate(turns)}
            for turn in todo_turns:
                _process_single_turn(turn, turn_index.get(turn.turn_key, 0))

        effective_error = precheck_error or runtime_error
        base_result: dict[str, Any] = {
            "session_id": sid,
            "transcript_path": saved["path"],
            "transcript_saved": True,
            "total_messages": saved["total_messages"],
            "appended_messages": saved["appended_messages"],
            "mode": mode,
            "standalone_session_summary_created": False,
            "scan_stats": scan_stats,
            "enqueued_orders": enqueued_orders,
            "pending_orders": pending_orders,
            "skipped_already_accepted": skipped_existing,
            "committed_records": committed_records,
            "created_paths": created_paths,
            "revoked_records": revoked_records,
            "revocation_daily_updates": revocation_daily_updates,
            "queue_stats": self.queue.stats(),
        }

        if mode == "queue_only":
            return {
                **base_result,
                "ok": True,
                "completed_extraction": False,
                "recoverable": bool(pending_orders),
            }

        if effective_error is not None and (enqueued_orders or pending_orders):
            return {
                **base_result,
                "ok": False,
                "completed_extraction": False,
                "recoverable": True,
                "errorCode": effective_error["errorCode"],
                "error": effective_error["error"],
                "model": effective_error.get("model"),
            }

        if pending_orders:
            return {
                **base_result,
                "ok": False,
                "completed_extraction": False,
                "recoverable": True,
                "errorCode": "EXTRACTION_INCOMPLETE",
                "error": f"{len(pending_orders)} pending order(s) were not extracted",
            }

        return {
            **base_result,
            "ok": True,
            "completed_extraction": True,
            "recoverable": False,
        }

    def process_pending_orders(
        self,
        *,
        extractor: Any,
        update_daily_index: bool = True,
        limit: int = 100,
        confirm_real_model: bool = False,
        allow_remote_model: bool = False,
    ) -> dict[str, Any]:
        """Recover pending queue orders chronologically using an authorized model extractor."""
        self.store.ensure_dirs()
        pending_rows = self.queue.list_orders(status="pending", limit=limit)
        if not pending_rows:
            return {
                "ok": True,
                "processed": 0,
                "committed_records": [],
                "created_paths": [],
                "remaining_pending": 0,
                "queue_stats": self.queue.stats(),
            }

        if extractor is None:
            return {
                "ok": False,
                "errorCode": "MODEL_UNCONFIGURED",
                "error": "No authorized model available to recover pending orders",
                "processed": 0,
                "committed_records": [],
                "created_paths": [],
                "remaining_pending": len(pending_rows),
                "recoverable": True,
                "queue_stats": self.queue.stats(),
            }

        committed_records: list[dict[str, Any]] = []
        created_paths: list[str] = []
        processed = 0
        failed_order_id: str | None = None
        error_code: str | None = None
        error_msg: str | None = None

        with self.store.mutation_lock():
            committed_sources = self.store.committed_source_identities()

        for row in pending_rows:
            order_id = str(row["order_id"])
            with self.store.mutation_lock():
                order = self.queue.get_order(order_id)
                if order is None or order.get("status") != "pending":
                    continue

                turn_dict = order["turn"]
                session_id = str(turn_dict["session_id"])
                if self.store.is_turn_revoked(session_id, str(turn_dict["msg_id"])):
                    self.queue.mark_revoked_orders()
                    continue

                turn = AuthorizedTurn(
                    turn_seq=int(turn_dict["turn_seq"]),
                    session_id=session_id,
                    msg_id=str(turn_dict["msg_id"]),
                    path=str(turn_dict["path"]),
                    line=int(turn_dict["line"]),
                    time=str(turn_dict["time"]),
                    known_at=str(turn_dict["known_at"]),
                    user=str(turn_dict["user"]),
                    sha256=str(turn_dict["sha256"]),
                    domain=str(turn_dict.get("domain", "default")),
                    allowed=bool(turn_dict.get("allowed", True)),
                )
                turn_ident = self.store.source_turn_identity(turn)
                already_done = turn_ident in committed_sources
                if not already_done and hasattr(self.queue, "is_source_accepted"):
                    already_done = self.queue.is_source_accepted(turn, committed_sources=committed_sources)
                if already_done:
                    committed_sources.add(turn_ident)
                    self.queue._mark_order_status(
                        order,
                        "superseded",
                        error="source turn already accepted",
                    )
                    continue

                fresh_prior = self.store.build_candidate_bank().prior(turn, parse_aware_time(turn.known_at))
                active_order = order
                active_order_id = order_id
                if set(fresh_prior.keys()) != set((order.get("prior") or {}).keys()) or any(
                    fresh_prior[k].record_id != (order.get("prior") or {}).get(k, {}).get("record_id")
                    for k in fresh_prior
                ):
                    rebuilt = self.queue.enqueue_turn(
                        turn,
                        fresh_prior,
                        domain=str(order.get("domain", "default")),
                        request_id=order.get("request_id"),
                    )
                    if rebuilt["order_id"] != order_id:
                        self.queue._mark_order_status(
                            order,
                            "superseded",
                            error=f"re-queued as {rebuilt['order_id']}",
                        )
                    if rebuilt["already_accepted"]:
                        committed_sources.add(turn_ident)
                        continue
                    active_order = rebuilt
                    active_order_id = str(rebuilt["order_id"])

            if hasattr(extractor, "resolve") and callable(extractor.resolve):
                resolution = extractor.resolve(session_id=session_id)
                if not resolution.available:
                    failed_order_id = active_order_id
                    error_code = resolution.error_code or "MODEL_UNCONFIGURED"
                    error_msg = resolution.reason
                    break
                if resolution.is_remote:
                    if not allow_remote_model:
                        failed_order_id = active_order_id
                        error_code = "REMOTE_MODEL_DISABLED"
                        error_msg = "Remote model recovery requires server-side remote model authorization"
                        break
                    if confirm_real_model is not True:
                        failed_order_id = active_order_id
                        error_code = "REAL_MODEL_DISABLED"
                        error_msg = "Remote model recovery requires explicit boolean confirmRealModel=true"
                        break

            try:
                raw_reply = extractor(active_order)
            except ModelAdapterError as exc:
                failed_order_id = active_order_id
                error_code = exc.error_code
                error_msg = str(exc)
                break
            except Exception as exc:
                failed_order_id = active_order_id
                error_code = "MODEL_CALL_FAILED"
                error_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                break

            res = self.queue.submit_receipt(
                active_order_id,
                raw_reply,
                update_daily_index=update_daily_index,
                source_mode="model_recovery",
            )
            if not res["ok"]:
                failed_order_id = active_order_id
                error_code = str(res.get("errorCode") or "RECEIPT_REJECTED")
                error_msg = str(res.get("error") or "receipt rejected")
                break
            committed_sources.add(turn_ident)
            if hasattr(self.queue, "supersede_pending_for_source"):
                self.queue.supersede_pending_for_source(
                    turn_ident,
                    keep_order_id=active_order_id,
                    reason=f"source turn accepted via {active_order_id}",
                )
            processed += 1
            committed_records.extend(res["committed"])
            created_paths.extend(res.get("created_paths") or [])

        stats = self.queue.stats()
        if error_code is not None:
            return {
                "ok": False,
                "errorCode": error_code,
                "error": error_msg,
                "failedOrderId": failed_order_id,
                "processed": processed,
                "committed_records": committed_records,
                "created_paths": created_paths,
                "remaining_pending": stats["pending"],
                "recoverable": stats["pending"] > 0,
                "queue_stats": stats,
            }

        return {
            "ok": True,
            "processed": processed,
            "committed_records": committed_records,
            "created_paths": created_paths,
            "remaining_pending": stats["pending"],
            "recoverable": stats["pending"] > 0,
            "queue_stats": stats,
        }
