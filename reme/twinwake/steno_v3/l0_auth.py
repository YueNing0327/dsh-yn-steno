"""L0 Authorization, Time Cutoff, Revocation Gate, and Reliable Session Projection.

Enforces:
- Single authorized snapshot (`AuthorizedView`) for all downstream L1-L4 stages.
- Strict fail-closed filtering on allowed_paths, revoked_ids, cutoff_turn, timestamp <= now, known_at <= now.
- RouteA fix baked in natively: reliable session resolution (`session` -> `session_id` -> `metadata` -> `path`),
  returning `None` for unprovenanced items instead of fabricating `chunk_{tid}` or silently collapsing to UTC date.
- Live pre-commit revocation re-check for L4 Commit Gate.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache
from hashlib import blake2b
import json
import os
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Iterable, Sequence
from uuid import uuid4

import yaml

try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
    _np = None

from .contracts import (
    AuthorizedRecord,
    AuthorizedView,
    EvidenceItem,
    LiveAuthChecker,
    PipelineProfile,
)


def _clean_nonempty_str(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    return None


def normalize_path(path: str | None) -> str:
    if not path or not isinstance(path, str):
        return ""
    return path.replace("\\", "/").strip()


def resolve_reliable_session(record: Mapping[str, Any]) -> str | None:
    """Resolve reliable session identity without fabricating synthetic chunk IDs (RouteA invariant)."""
    meta = record.get("metadata")
    source = record.get("source")
    if meta is None or not isinstance(meta, Mapping):
        meta = {}
    if source is None or not isinstance(source, Mapping):
        source = {}
    for candidate in (
        source.get("session"),
        source.get("session_id"),
        record.get("session"),
        record.get("session_id"),
        meta.get("session"),
        meta.get("session_id"),
        source.get("path"),
        record.get("path"),
    ):
        cleaned = _clean_nonempty_str(candidate)
        if cleaned is not None:
            return normalize_path(cleaned) if ("/" in cleaned or "\\" in cleaned) else cleaned
    return None


def floor_datetime_to_minute(dt: datetime) -> datetime:
    """Floor a datetime to whole-minute precision (discarding seconds and microseconds)."""
    return dt.replace(second=0, microsecond=0)


@lru_cache(maxsize=32768)
def _parse_iso_timestamp_str_cached(s: str, strict: bool) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        if strict:
            return None
        # Legacy timestamps may include a non-ISO suffix after YYYY-MM-DD.
        if len(s) >= 10:
            try:
                dt = datetime.fromisoformat(s[:10])
                return dt.replace(tzinfo=timezone.utc)
            except ValueError:
                return None
    return None


def parse_iso_timestamp(value: Any, *, strict: bool = False) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        return _parse_iso_timestamp_str_cached(value.strip(), strict)
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        # Epoch ms or seconds
        try:
            sec = float(value) / 1000.0 if abs(float(value)) > 1e11 else float(value)
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return None


def compute_source_version(record_id: str, path: str, user_text: str, assistant_text: str, raw_text: str) -> str:
    source = f"{record_id}|{path}|{user_text}\x00{assistant_text}\x00{raw_text}"
    return blake2b(source.encode("utf-8", errors="replace"), digest_size=10).hexdigest()


def _is_daily_index(path: str) -> bool:
    p = normalize_path(path).lower()
    return p.endswith("/index.md") or "/daily_index" in p or p.endswith("daily_index.md")


def build_authorized_view(
    *,
    query: str,
    raw_records: Sequence[Mapping[str, Any]],
    now: datetime | str | None = None,
    cutoff_turn: int | None = None,
    domain: str = "default",
    auth_version: str = "v1",
    allowed_paths: Iterable[str] | None = None,
    revoked_ids: Iterable[str] | None = None,
    profile: PipelineProfile | None = None,
    scoped_filter_active: bool = False,
    live_auth_checker: LiveAuthChecker | None = None,
    request_id: str | None = None,
) -> AuthorizedView:
    """Freeze and authorize all candidate records once at L0."""
    now_dt = parse_iso_timestamp(now) or datetime.now(tz=timezone.utc)
    allowed_set = (
        frozenset(normalize_path(p) for p in allowed_paths if _clean_nonempty_str(p))
        if allowed_paths is not None
        else None
    )
    revoked_set = frozenset(str(x).strip() for x in (revoked_ids or ()) if str(x).strip())
    prof = profile or PipelineProfile()
    req_id = request_id or f"steno3-{uuid4().hex[:12]}"

    from .p1_context import setting

    carry_status = (
        setting("STENO_351_CLOCK_GATE") in {"render_only", "full"}
        or setting("STENO_351_UPDATE_BADGE") in {"explicit", "strict_lexical"}
    )
    update_badge = setting("STENO_351_UPDATE_BADGE") in {"explicit", "strict_lexical"}
    inline_date = setting("STENO_351_INLINE_DATE") == "strict"
    admitted: list[AuthorizedRecord] = []
    rejected: dict[str, str] = {}

    for idx, rec in enumerate(raw_records):
        rid = _clean_nonempty_str(rec.get("id") or rec.get("record_id") or rec.get("source_id")) or f"rec_{idx}"
        rec_extra = rec.get("extra") if isinstance(rec.get("extra"), Mapping) else {}
        status_val = _clean_nonempty_str(rec.get("status") or rec_extra.get("status"))
        if (
            rid in revoked_set
            or rec.get("revoked") is True
            or rec.get("_REVOKED") is True
            or (status_val is not None and status_val.lower() == "revoked")
        ):
            rejected[rid] = "revoked"
            continue
        if rec.get("secret") is True or rec.get("_SECRET") is True:
            rejected[rid] = "secret_blocked"
            continue

        path = normalize_path(rec.get("path") or (rec.get("source") or {}).get("path") or "")
        if allowed_set is not None and path not in allowed_set:
            rejected[rid] = "path_not_authorized"
            continue

        turn_val = rec.get("turn")
        turn_int = int(turn_val) if isinstance(turn_val, int) and not isinstance(turn_val, bool) else None
        if cutoff_turn is not None:
            if turn_int is None:
                rejected[rid] = "missing_turn_under_cutoff"
                continue
            if turn_int > cutoff_turn:
                rejected[rid] = "after_cutoff_turn"
                continue

        raw_ts_obj = rec.get("timestamp")
        if raw_ts_obj is None:
            raw_ts_obj = rec.get("time")
        if raw_ts_obj is None:
            raw_ts_obj = rec.get("spoken_at")
        markdown = path.lower().endswith(".md")
        ts_dt = parse_iso_timestamp(raw_ts_obj, strict=markdown)
        if markdown and raw_ts_obj is not None and ts_dt is None:
            rejected[rid] = "invalid_timestamp"
            continue
        if ts_dt is not None and ts_dt > now_dt:
            rejected[rid] = "future_timestamp"
            continue
        ts_raw = _clean_nonempty_str(raw_ts_obj) or (ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if ts_dt is not None else None)

        raw_known_obj = rec.get("known_at")
        known_dt = ts_dt if raw_known_obj is raw_ts_obj else parse_iso_timestamp(raw_known_obj, strict=markdown)
        if markdown and raw_known_obj is not None and known_dt is None:
            rejected[rid] = "invalid_known_at"
            continue
        if known_dt is not None and known_dt > now_dt:
            rejected[rid] = "future_known_at"
            continue
        known_raw = _clean_nonempty_str(raw_known_obj) or (known_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if known_dt is not None else None)

        user_text = str(rec.get("user") or rec.get("user_text") or "").strip()
        assistant_text = str(rec.get("assistant") or rec.get("assistant_text") or "").strip()
        raw_text = str(rec.get("text") or rec.get("raw_text") or "").strip()
        if not user_text and not assistant_text and not raw_text:
            rejected[rid] = "empty_content"
            continue

        start_line = int(rec.get("start_line") or rec.get("line") or 0)
        end_line = int(rec.get("end_line") or start_line)
        src_ver = _clean_nonempty_str(rec.get("source_version")) or compute_source_version(
            rid, path, user_text, assistant_text, raw_text
        )

        if live_auth_checker is not None:
            try:
                if not live_auth_checker(rid, path, src_ver):
                    rejected[rid] = "live_auth_denied"
                    continue
            except Exception:
                rejected[rid] = "live_auth_error"
                continue

        session_id = resolve_reliable_session(rec)
        entity_values = rec.get("entity_keys") or rec.get("entities")
        superseded = rec.get("supersedes_ids") or rec.get("supersedes")
        entities = tuple(s for e in entity_values if (s := str(e).strip())) if entity_values else ()
        supersedes = tuple(s for e in superseded if (s := str(e).strip())) if superseded else ()
        emb_raw = rec.get("embedding")
        if _np is not None and isinstance(emb_raw, _np.ndarray):
            if emb_raw.ndim == 1 and emb_raw.shape[0] > 0 and emb_raw.dtype.kind in ("i", "u", "f"):
                if emb_raw.dtype == _np.float32 and not emb_raw.flags.writeable:
                    emb = emb_raw
                else:
                    arr = _np.array(emb_raw, dtype=_np.float32, copy=True)
                    arr.setflags(write=False)
                    emb = arr
            else:
                emb = None
        elif isinstance(emb_raw, (list, tuple)) and emb_raw:
            emb = tuple(float(x) for x in emb_raw)
        else:
            emb = None

        extra = dict(rec.get("extra") or {})
        if carry_status and status_val:
            extra.setdefault("status", status_val)
            extra["_source_status"] = status_val
        if update_badge:
            for key in ("domain", "auth_domain", "scope", "owner", "user_id", "cancelled", "canceled"):
                if key in rec:
                    extra["_source_" + key] = rec[key]
        if inline_date or update_badge:
            # A generated UTC-looking suffix is not proof of a local speaking time.
            if isinstance(raw_ts_obj, datetime) and raw_ts_obj.tzinfo is not None:
                ts_raw = raw_ts_obj.isoformat()
            elif not isinstance(raw_ts_obj, str):
                extra["_uncertain_timestamp"] = True
        for k in ("five4_op", "five4_item", "five4_target", "date_clue_text", "event_type", "channel_hint", "is_recent", "is_neighbor"):
            if k in rec and k not in extra:
                extra[k] = rec[k]
        from .stage1_guards import extract_origin_fields
        from .v4_index import extract_v4_fields, v4_metadata_passthrough_enabled

        if v4_metadata_passthrough_enabled():
            for ok, ov in extract_origin_fields(rec, rec_extra).items():
                extra.setdefault(ok, ov)
            for vk, vv in extract_v4_fields(rec, rec_extra).items():
                extra.setdefault(vk, vv)
            if "five4_op" not in extra:
                raw_op = _clean_nonempty_str(rec.get("op") or rec_extra.get("op"))
                if raw_op is not None:
                    extra["five4_op"] = raw_op

        admitted.append(
            AuthorizedRecord(
                record_id=rid,
                path=path,
                start_line=start_line,
                end_line=end_line,
                source_version=src_ver,
                session_id=session_id,
                turn=turn_int,
                timestamp=ts_raw,
                known_at=known_raw,
                user_text=user_text,
                assistant_text=assistant_text,
                raw_text=raw_text,
                entity_keys=entities,
                supersedes_ids=supersedes,
                embedding=emb,
                is_daily_index=bool(rec.get("is_daily_index")) or _is_daily_index(path),
                extra=extra,
            )
        )

    return AuthorizedView(
        request_id=req_id,
        domain=domain,
        query=query,
        now=now_dt,
        cutoff_turn=cutoff_turn,
        auth_version=auth_version,
        allowed_paths=allowed_set,
        revoked_ids=revoked_set,
        records=tuple(admitted),
        profile=prof,
        scoped_filter_active=scoped_filter_active,
        live_auth_checker=live_auth_checker,
        rejected_by_l0=rejected,
    )


def verify_commit_authorization(
    view: AuthorizedView,
    items: Sequence[EvidenceItem],
) -> tuple[bool, tuple[str, ...]]:
    """Pre-commit live authorization re-check (fail-closed against mid-request revocations)."""
    if view.live_auth_checker is None:
        return True, ()
    failed: list[str] = []
    for item in items:
        try:
            ok = view.live_auth_checker(item.span.root_id, item.span.path, item.span.source_version)
        except Exception:
            ok = False
        if not ok:
            failed.append(item.item_id)
    return (len(failed) == 0), tuple(failed)


# ---------------------------------------------------------------------------
# Lightweight direct_memory/policy.json & Markdown frontmatter gate (F3 / F4)
# ---------------------------------------------------------------------------

class DirectPolicySnapshot:
    """Immutable snapshot of workspace metadata/direct_memory/policy.json."""

    __slots__ = (
        "revoked_sessions",
        "revoked_msg_ids",
        "revoked_turn_keys",
        "revoked_record_ids",
    )

    def __init__(
        self,
        *,
        revoked_sessions: Iterable[str] = (),
        revoked_msg_ids: Iterable[str] = (),
        revoked_turn_keys: Iterable[str] = (),
        revoked_record_ids: Iterable[str] = (),
    ) -> None:
        self.revoked_sessions = frozenset(str(x).strip() for x in revoked_sessions if str(x).strip())
        self.revoked_msg_ids = frozenset(str(x).strip() for x in revoked_msg_ids if str(x).strip())
        self.revoked_turn_keys = frozenset(str(x).strip() for x in revoked_turn_keys if str(x).strip())
        self.revoked_record_ids = frozenset(str(x).strip() for x in revoked_record_ids if str(x).strip())

    def is_empty(self) -> bool:
        return not (
            self.revoked_sessions
            or self.revoked_msg_ids
            or self.revoked_turn_keys
            or self.revoked_record_ids
        )

    def revoked_id_tokens(self) -> frozenset[str]:
        return self.revoked_record_ids | self.revoked_turn_keys

    def matches_metadata(self, meta: Mapping[str, Any] | None) -> bool:
        if not isinstance(meta, Mapping) or self.is_empty():
            return False
        rid = _clean_nonempty_str(meta.get("record_id"))
        if rid and rid in self.revoked_record_ids:
            return True
        sid = _clean_nonempty_str(meta.get("session_id") or meta.get("session"))
        if sid and sid in self.revoked_sessions:
            return True
        src = meta.get("src")
        if isinstance(src, (list, tuple)):
            for item in src:
                if not isinstance(item, Mapping):
                    continue
                p_sid = _clean_nonempty_str(item.get("session_id"))
                p_mid = _clean_nonempty_str(item.get("msg_id"))
                if p_sid and p_sid in self.revoked_sessions:
                    return True
                if p_mid and p_mid in self.revoked_msg_ids:
                    return True
                if p_sid and p_mid and f"{p_sid}:{p_mid}" in self.revoked_turn_keys:
                    return True
        return False


_DIRECT_POLICY_CACHE: dict[str, tuple[int, int, DirectPolicySnapshot | None]] = {}
_FRONTMATTER_CACHE: dict[str, tuple[int, int, dict[str, Any] | None]] = {}
_FRONTMATTER_CACHE_LIMIT = 4096
_FRONTMATTER_HEAD_BYTES = 16384


def load_direct_policy(
    workspace_dir: str | Path | None,
    *,
    metadata_dir: str = "metadata",
) -> DirectPolicySnapshot | None:
    """Load workspace direct_memory/policy.json with mtime+size caching.

    Returns None with minimal overhead (single stat) when policy.json does not exist
    or contains no revocations.
    """
    if not workspace_dir:
        return None
    policy_path = Path(workspace_dir) / metadata_dir / "direct_memory" / "policy.json"
    key = str(policy_path)
    try:
        st = os.stat(policy_path)
    except OSError:
        _DIRECT_POLICY_CACHE.pop(key, None)
        return None
    cached = _DIRECT_POLICY_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, Mapping):
        snap = None
    else:
        snap = DirectPolicySnapshot(
            revoked_sessions=raw.get("revoked_sessions") or () if isinstance(raw.get("revoked_sessions"), list) else (),
            revoked_msg_ids=raw.get("revoked_msg_ids") or () if isinstance(raw.get("revoked_msg_ids"), list) else (),
            revoked_turn_keys=raw.get("revoked_turn_keys") or () if isinstance(raw.get("revoked_turn_keys"), list) else (),
            revoked_record_ids=raw.get("revoked_record_ids") or () if isinstance(raw.get("revoked_record_ids"), list) else (),
        )
        if snap.is_empty():
            snap = None
    _DIRECT_POLICY_CACHE[key] = (st.st_mtime_ns, st.st_size, snap)
    return snap


def extract_markdown_frontmatter_fast(content: str) -> dict[str, Any] | None:
    """Extract YAML frontmatter dict from Markdown text without full-body parsing."""
    if not content:
        return None
    if content.startswith("\ufeff"):
        content = content[1:]
    if content.startswith("---\n"):
        start = 4
    elif content.startswith("---\r\n"):
        start = 5
    else:
        return None
    end_idx = -1
    pos = start
    length = len(content)
    while pos < length:
        nl = content.find("\n", pos)
        line = content[pos:] if nl == -1 else content[pos:nl]
        if line.rstrip("\r") in ("---", "..."):
            end_idx = pos
            break
        if nl == -1:
            break
        pos = nl + 1
    if end_idx == -1:
        return None
    block = content[start:end_idx]
    if not block.strip():
        return None
    try:
        parsed = yaml.safe_load(block)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_markdown_frontmatter_cached(abs_path: Path) -> dict[str, Any] | None:
    key = str(abs_path)
    try:
        st = os.stat(abs_path)
    except OSError:
        _FRONTMATTER_CACHE.pop(key, None)
        return None
    cached = _FRONTMATTER_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        with abs_path.open("rb") as fh:
            head = fh.read(_FRONTMATTER_HEAD_BYTES)
        meta = extract_markdown_frontmatter_fast(head.decode("utf-8", errors="replace"))
    except OSError:
        return None
    if len(_FRONTMATTER_CACHE) >= _FRONTMATTER_CACHE_LIMIT:
        _FRONTMATTER_CACHE.clear()
    _FRONTMATTER_CACHE[key] = (st.st_mtime_ns, st.st_size, meta)
    return meta


def _parse_gate_time(value: Any, *, now_local_tz) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=now_local_tz)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=now_local_tz)
    return parse_iso_timestamp(value, strict=True)


def check_markdown_memory_gate(
    content: str,
    *,
    now: datetime | None = None,
    policy: DirectPolicySnapshot | None = None,
) -> tuple[bool, str | None]:
    """Return (allowed, rejection_code) for agent-facing reads of a Markdown memory file."""
    meta = extract_markdown_frontmatter_fast(content)
    if not meta:
        return True, None
    status_val = _clean_nonempty_str(meta.get("status"))
    if (
        meta.get("revoked") is True
        or meta.get("_REVOKED") is True
        or (status_val is not None and status_val.lower() == "revoked")
    ):
        return False, "memory_revoked"
    if meta.get("secret") is True or meta.get("_SECRET") is True:
        return False, "memory_restricted"
    if policy is not None and policy.matches_metadata(meta):
        return False, "memory_revoked"

    now_dt = now if now is not None else datetime.now(tz=timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    local_tz = now_dt.astimezone().tzinfo or timezone.utc
    for field in ("timestamp", "time", "spoken_at", "known_at"):
        raw = meta.get(field)
        if raw is None:
            continue
        dt = _parse_gate_time(raw, now_local_tz=local_tz)
        if dt is not None and dt > now_dt:
            return False, "future_memory"
    return True, None


def build_direct_policy_live_checker(
    workspace_dir: str | Path | None,
    *,
    metadata_dir: str = "metadata",
) -> tuple[frozenset[str], LiveAuthChecker | None]:
    """Build an optional live_auth_checker backed by workspace direct_memory/policy.json.

    Returns (frozenset(), None) when no active policy exists (zero overhead).
    """
    policy = load_direct_policy(workspace_dir, metadata_dir=metadata_dir)
    if policy is None:
        return frozenset(), None
    ws_root = Path(workspace_dir).resolve()  # type: ignore[arg-type]
    revoked_tokens = policy.revoked_id_tokens()

    def _checker(root_id: str, path: str, _source_version: str) -> bool:
        rid = str(root_id or "").strip()
        if rid and rid in revoked_tokens:
            return False
        norm = normalize_path(path)
        if not norm:
            return True
        low = norm.lower()
        if low.endswith(".jsonl") and "/dialog/" in low:
            stem = Path(norm).stem
            if stem in policy.revoked_sessions:
                return False
            return True
        if not (low.endswith(".md") or low.endswith(".markdown")):
            return True
        candidate = Path(norm)
        target = candidate if candidate.is_absolute() else (ws_root / candidate)
        try:
            resolved = target.resolve()
            if not resolved.is_relative_to(ws_root):
                return True
        except OSError:
            return True
        meta = _read_markdown_frontmatter_cached(resolved)
        if not meta:
            return True
        status_val = _clean_nonempty_str(meta.get("status"))
        if (
            meta.get("revoked") is True
            or meta.get("_REVOKED") is True
            or (status_val is not None and status_val.lower() == "revoked")
        ):
            return False
        if policy.matches_metadata(meta):
            return False
        return True

    return revoked_tokens, _checker
