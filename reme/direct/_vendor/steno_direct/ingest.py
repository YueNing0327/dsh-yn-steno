"""Direct five-field memory store, verbatim transcript persistence, candidate indexing,
relation ledger, revocation propagation, and optional long-term-only daily index.

Core invariants (user architectural decision):
1. NEVER persist standalone session summaries (no daily/<date>/<session>.md).
2. Original conversations are stored verbatim under session/dialog/<session_id>.jsonl
   and are NEVER modified by summary target/op operations or revocations.
3. Long-term summaries are written directly per item using the five-field schema
   (item/text/target/op/src) as create-only Markdown notes under digest/direct/.
4. Optional daily/<YYYY-MM-DD>.md index points ONLY to long-term summaries under
   digest/direct/ inside <!-- notes:auto --> ... <!-- /notes:auto --> markers,
   preserving any handwritten content outside the auto block verbatim.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import re
from typing import Any

import frontmatter

from .models import (
    ALLOWED_ACTION_FIELDS,
    CLOSING_OPERATIONS,
    FIVE_FIELDS,
    FIVE_FIELD_INSTRUCTION,
    INDEPENDENT_OPERATIONS,
    MANAGED_BY,
    MAX_CANDIDATES,
    MAX_ENTITIES_PER_NOTE,
    MAX_ITEM_LEN,
    MAX_TEXT_LEN,
    OPERATIONS,
    POLICY_NAME,
    SCHEMA_VERSION,
    SOURCE_ORIGIN,
    SUPERSEDING_OPERATIONS,
    AuthorizedTurn,
    DirectRecord,
    SourcePointer,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    create_only_write_text,
    digest,
    extract_terms,
    normalize_and_filter_entities,
    normalize_due_object,
    normalize_event_key,
    normalize_facet,
    normalize_origin_turns,
    normalize_rel_path,
    now_iso,
    parse_aware_time,
    parse_json_strict,
    safe_resolve_under,
    safe_slug,
    sha_text,
    validate_session_id,
)

_NOTES_OPEN = "<!-- notes:auto -->"
_NOTES_CLOSE = "<!-- /notes:auto -->"
_TIME_ALIASES = ("created_at", "time", "timestamp", "time_created", "createdAt", "timeCreated")
_DUE_CHANGE_CUE_RE = re.compile(
    r"取消|作废|撤销|改期|改到|改成|改为|推迟|提前到|顺延|延期|延后|替换|换成|提醒|预约|日程|截止|"
    r"\b(?:cancel(?:led|ed)?|reschedul\w*|postpon\w*|remind\w*|deadline|appointment)\b",
    re.IGNORECASE,
)


def _extract_message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    if isinstance(msg.get("user"), str):
        return msg["user"]
    return ""


def sanitize_message_for_transcript(raw_msg: dict[str, Any], *, default_time: str | None = None) -> dict[str, Any]:
    """Normalize and sanitize a conversation message while preserving verbatim text.

    Matches ReMe 3.4.1 AutoMemoryStep._sanitize_msg_for_save safety rules:
    - strips tool_result blocks (so recalled memory never masquerades as user speech)
    - strips inline base64 data blocks
    - preserves user/assistant verbatim text, id, role, created_at, and optional known_at/metadata.
    """
    if not isinstance(raw_msg, dict):
        raise ValueError("each message must be a JSON object")

    msg = dict(raw_msg)
    role = str(msg.get("role") or "").strip().lower()
    if role not in {"user", "assistant", "system"}:
        raise ValueError(f"unsupported message role: {role!r}")

    # Resolve timestamp preserving explicit timezone.
    ts_value = None
    for alias in _TIME_ALIASES:
        if msg.get(alias):
            ts_value = msg[alias]
            break
    if ts_value is None and isinstance(msg.get("metadata"), dict):
        for alias in _TIME_ALIASES:
            if msg["metadata"].get(alias):
                ts_value = msg["metadata"][alias]
                break
    if ts_value is None:
        ts_value = default_time or now_iso()
    ts_dt = parse_aware_time(ts_value)
    created_at = ts_dt.isoformat()

    content = msg.get("content")
    if isinstance(content, str):
        sanitized_content: list[dict[str, Any]] = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        sanitized_content = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_result":
                continue
            if btype == "data" and isinstance(block.get("source"), dict) and block["source"].get("type") == "base64":
                continue
            sanitized_content.append(dict(block))
    else:
        sanitized_content = []

    msg_id = str(msg.get("id") or "").strip()
    if not msg_id:
        msg_id = "msg-" + digest([role, created_at, sanitized_content])[:16]

    out: dict[str, Any] = {
        "id": msg_id,
        "role": role,
        "name": str(msg.get("name") or role),
        "content": sanitized_content,
        "created_at": created_at,
    }
    if msg.get("known_at") is not None:
        known_dt = parse_aware_time(msg["known_at"])
        if ts_dt > known_dt:
            raise ValueError("known_at cannot precede message created_at")
        out["known_at"] = known_dt.isoformat()
    if "allowed" in msg:
        out["allowed"] = bool(msg["allowed"])
    if "authorized" in msg:
        out["authorized"] = bool(msg["authorized"])
    if "revoked" in msg:
        out["revoked"] = bool(msg["revoked"])
    if isinstance(msg.get("domain"), str) and msg["domain"].strip():
        out["domain"] = msg["domain"].strip()
    if isinstance(msg.get("metadata"), dict):
        # Copy safe scalar metadata only; never store secrets.
        safe_meta = {
            k: v
            for k, v in msg["metadata"].items()
            if k in {"known_at", "domain", "allowed", "authorized", "revoked", "withdrawn", "denied", "source"}
        }
        if safe_meta:
            out["metadata"] = safe_meta
    return out


class CandidateBank:
    """Committed summary candidate index matching d12p five-field rules.

    - Only committed, non-revoked, open summaries are eligible candidates.
    - edit/replace/cancel/drop close their target at the action's known_at.
    - none/drop/cancel do not enter the active candidate pool.
    - Returns up to 14 candidates ranked by lexical overlap then recency.
    """

    def __init__(self) -> None:
        self.notes: list[tuple[DirectRecord, datetime]] = []
        self.index: dict[str, list[int]] = defaultdict(list)
        self.closed: dict[str, datetime] = {}

    def reset_boundary(self) -> None:
        """Sever candidate links across a revocation/denial boundary."""
        self.notes.clear()
        self.index.clear()
        self.closed.clear()

    def add(self, record: DirectRecord) -> None:
        if record.revoked or record.status == "revoked":
            return
        op = record.op[0]
        at = parse_aware_time(record.known_at)
        if op in CLOSING_OPERATIONS and record.target and record.target[0] is not None:
            target_id = record.target[0]
            prev = self.closed.get(target_id)
            self.closed[target_id] = at if prev is None or at < prev else prev
        if op in {"none", "drop", "cancel"}:
            return
        idx = len(self.notes)
        self.notes.append((record, at))
        term_parts = [record.item, record.text]
        if record.entities:
            term_parts.extend(record.entities)
        if record.ev:
            term_parts.append(record.ev)
        for token in set(extract_terms("\n".join(term_parts))):
            self.index[token].append(idx)

    def prior(self, turn: AuthorizedTurn, clock: datetime) -> dict[str, DirectRecord]:
        def eligible(k: int) -> bool:
            old, known = self.notes[k]
            if old.revoked or old.status == "revoked":
                return False
            closure = self.closed.get(old.record_id)
            seq_ok = (old.session_id != turn.session_id) or (old.publish_seq < turn.turn_seq)
            return (closure is None or closure > clock) and known <= clock and seq_ok

        relevance: dict[int, float] = defaultdict(float)
        for token in set(extract_terms(turn.user)):
            for k in self.index.get(token, ()):
                if eligible(k):
                    relevance[k] += 1.0
        if relevance and _DUE_CHANGE_CUE_RE.search(turn.user):
            for k in list(relevance.keys()):
                due_obj = self.notes[k][0].due
                if isinstance(due_obj, dict) and due_obj.get("s") in {"active", "rescheduled"}:
                    relevance[k] *= 1.25
        lexical = sorted(relevance, key=lambda k: (-relevance[k], -k))
        recent = (k for k in reversed(range(len(self.notes))) if k not in relevance and eligible(k))
        selected = lexical[:MAX_CANDIDATES]
        selected.extend(islice(recent, MAX_CANDIDATES - len(selected)))
        return {f"p{i}": self.notes[k][0] for i, k in enumerate(selected, 1)}


def build_five_field_order_payload(
    turn: AuthorizedTurn,
    prior: dict[str, DirectRecord],
    *,
    domain: str = "default",
) -> dict[str, Any]:
    """Build exact deterministic five-field extraction payload and request_sha256."""
    history = [[alias, rec.item, rec.known_at, rec.text] for alias, rec in prior.items()]
    payload: dict[str, Any] = {
        "policy": POLICY_NAME,
        "instruction": FIVE_FIELD_INSTRUCTION,
        "turn": ["u", turn.time, turn.user],
        "history": history,
    }
    prior_anchors: dict[str, dict[str, Any]] = {}
    for alias, rec in prior.items():
        anchor: dict[str, Any] = {}
        if rec.ev:
            anchor["ev"] = rec.ev
        if rec.entities:
            anchor["ent"] = list(rec.entities)
        if rec.due:
            anchor["due"] = dict(rec.due)
        if rec.fc:
            anchor["fc"] = rec.fc
        if anchor:
            prior_anchors[alias] = anchor
    if prior_anchors:
        payload["prior_anchors"] = prior_anchors
    authority = {
        "domain": domain,
        "source": turn.pointer.to_dict(),
        "prior_ids": [rec.record_id for rec in prior.values()],
    }
    request_sha256 = digest([payload, authority])
    return {
        "request_sha256": request_sha256,
        "payload": payload,
        "authority": authority,
    }


def validate_and_materialize_actions(
    *,
    turn: AuthorizedTurn,
    prior: dict[str, DirectRecord],
    request_sha256: str,
    raw_items: Any,
    known_at: str | None = None,
    domain: str = "default",
    digest_dir: str = "digest",
    direct_subdir: str = "direct",
) -> list[DirectRecord]:
    """Strictly validate five-field model/synthetic output and produce DirectRecords.

    All-or-nothing: raises ValueError on any schema, title, candidate, duplicate,
    or source-pointer violation so nothing is partially committed.
    """
    if isinstance(raw_items, str):
        try:
            items = parse_json_strict(raw_items)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"invalid or duplicate JSON: {exc}") from None
    else:
        items = raw_items

    if not isinstance(items, list) or not items:
        raise ValueError("response must be a non-empty JSON array of five-field actions")

    effective_known = known_at or turn.known_at
    known_dt = parse_aware_time(effective_known)
    turn_known_dt = parse_aware_time(turn.known_at)
    if known_dt < turn_known_dt:
        raise ValueError("publication known_at cannot precede turn known_at")

    day_str = known_dt.date().isoformat()
    seen: set[str] = set()
    records: list[DirectRecord] = []

    for idx, entry in enumerate(items):
        if type(entry) is not dict:
            raise ValueError(f"action[{idx}] must be a JSON object")
        entry_keys = set(entry.keys())
        if not FIVE_FIELDS.issubset(entry_keys) or not entry_keys.issubset(ALLOWED_ACTION_FIELDS):
            raise ValueError(
                f"action[{idx}] must contain required keys item, text, target, op, src (optional: ent, ev, due, fc, ot)"
            )
        if "ent" in entry and "entities" in entry:
            raise ValueError(f"action[{idx}] must not specify both 'ent' and 'entities'")
        fp = digest(entry)
        if fp in seen:
            raise ValueError(f"action[{idx}] is a duplicate action")
        seen.add(fp)

        item_title = entry["item"]
        text_body = entry["text"]
        if (
            type(item_title) is not str
            or not item_title.strip()
            or len(item_title) > MAX_ITEM_LEN
            or any(ord(ch) < 32 for ch in item_title)
        ):
            raise ValueError(f"action[{idx}].item invalid (non-empty <= {MAX_ITEM_LEN} chars, no control chars)")
        if (
            type(text_body) is not str
            or not text_body.strip()
            or len(text_body) > MAX_TEXT_LEN
            or any(ord(ch) < 32 for ch in text_body)
        ):
            raise ValueError(f"action[{idx}].text invalid (non-empty <= {MAX_TEXT_LEN} chars, no control chars)")

        if entry["src"] != [["u"]]:
            raise ValueError(f"action[{idx}].src must be [[\"u\"]]")
        if type(entry["op"]) is not list or len(entry["op"]) != 1:
            raise ValueError(f"action[{idx}].op must be a single-element list")
        if type(entry["target"]) is not list or len(entry["target"]) != 1:
            raise ValueError(f"action[{idx}].target must be a single-element list")

        (op_val,) = entry["op"]
        (target_alias,) = entry["target"]
        if type(op_val) is not str or op_val not in OPERATIONS:
            raise ValueError(f"action[{idx}].op unknown operation: {op_val!r}")

        has_explicit_ent = ("ent" in entry) or ("entities" in entry)
        raw_ent = entry["ent"] if "ent" in entry else entry.get("entities")
        try:
            filtered_ent = normalize_and_filter_entities(raw_ent, strict_type=has_explicit_ent)
        except ValueError as exc:
            raise ValueError(f"action[{idx}]: {exc}") from None

        try:
            ev_val = normalize_event_key(entry.get("ev"), strict_type=("ev" in entry))
        except ValueError as exc:
            raise ValueError(f"action[{idx}]: {exc}") from None

        try:
            due_val = normalize_due_object(entry.get("due"), strict_type=("due" in entry))
        except ValueError as exc:
            raise ValueError(f"action[{idx}]: {exc}") from None

        try:
            fc_val = normalize_facet(entry.get("fc"), strict_type=("fc" in entry))
        except ValueError as exc:
            raise ValueError(f"action[{idx}]: {exc}") from None

        try:
            raw_ot = normalize_origin_turns(entry.get("ot"), strict_type=("ot" in entry))
        except ValueError as exc:
            raise ValueError(f"action[{idx}]: {exc}") from None

        supersedes: list[str] = []
        if op_val in INDEPENDENT_OPERATIONS:
            if target_alias is not None:
                raise ValueError(f"action[{idx}] with op={op_val!r} must have target=[null]")
            target_id: str | None = None
            if op_val == "none":
                filtered_ent = []
                ev_val = None
                due_val = None
                fc_val = None
                raw_ot = []
        else:
            if type(target_alias) is not str or target_alias not in prior:
                raise ValueError(f"action[{idx}] references unavailable candidate target: {target_alias!r}")
            parent = prior[target_alias]
            if item_title != parent.item:
                raise ValueError(
                    f"action[{idx}] must inherit target item verbatim: expected {parent.item!r}, got {item_title!r}"
                )
            target_id = parent.record_id
            if op_val in SUPERSEDING_OPERATIONS:
                supersedes.append(parent.record_id)
            # Guard #1: canonical ev & entity inheritance on updates (prevents synonym fragmentation).
            if parent.ev:
                ev_val = parent.ev
            if parent.entities:
                if op_val in {"add", "confirm"}:
                    filtered_ent = normalize_and_filter_entities(
                        [*parent.entities, *filtered_ent],
                        max_entities=MAX_ENTITIES_PER_NOTE,
                        strict_type=False,
                    )
                elif not filtered_ent:
                    filtered_ent = list(parent.entities[:MAX_ENTITIES_PER_NOTE])
            # Write-10 v4: deterministic due transition & facet inheritance on updates.
            if parent.due:
                if op_val in {"cancel", "drop"}:
                    if due_val is None:
                        due_val = {"d": parent.due["d"], "s": "cancelled"}
                    elif due_val["s"] not in {"cancelled", "done"}:
                        due_val = {**due_val, "s": "cancelled"}
                elif op_val in {"edit", "replace"} and due_val is not None:
                    if due_val["d"] != parent.due["d"]:
                        next_due = dict(due_val)
                        if next_due["s"] == "active":
                            next_due["s"] = "rescheduled"
                        next_due.setdefault("prev", parent.due["d"])
                        due_val = next_due
            if fc_val is None and parent.fc:
                fc_val = parent.fc

        if due_val is not None and fc_val is None:
            fc_val = "due"

        # Anchor origin turns strictly within causal bounds (<= turn.turn_seq) for v4 structured notes.
        has_v4_struct = bool(ev_val or due_val or fc_val or raw_ot)
        ot_val: list[int] = []
        if op_val != "none" and has_v4_struct:
            bounded_ot = {t for t in raw_ot if t <= turn.turn_seq}
            if turn.turn_seq > 0:
                bounded_ot.add(turn.turn_seq)
            ot_val = sorted(bounded_ot)

        rec_hash = digest([request_sha256, entry, known_dt.isoformat()])
        record_id = f"steno-direct-v1-{rec_hash[:24]}"
        slug = safe_slug(item_title, max_len=24)
        note_path = normalize_rel_path(f"{digest_dir}/{direct_subdir}/{day_str}/{slug}-{rec_hash[:12]}.md")

        status = "active"
        if op_val == "cancel":
            status = "cancelled"
        elif op_val == "drop":
            status = "dropped"
        elif op_val == "none":
            status = "noop"

        records.append(
            DirectRecord(
                record_id=record_id,
                domain=domain,
                publish_seq=turn.turn_seq,
                known_at=known_dt.isoformat(),
                timestamp=turn.time,
                session_id=turn.session_id,
                item=item_title,
                text=text_body,
                target=[target_id],
                op=[op_val],
                src=[turn.pointer],
                note_path=note_path,
                status=status,
                revoked=False,
                supersedes_ids=supersedes,
                request_sha256=request_sha256,
                entities=filtered_ent,
                ev=ev_val,
                due=due_val,
                fc=fc_val,
                ot=ot_val,
            )
        )
    return records


def render_direct_summary_markdown(record: DirectRecord, *, target_note_path: str | None = None) -> str:
    """Render a short five-field long-term summary note compatible with 3.4.1 indexing."""
    op_val = record.op[0]
    target_id = record.target[0]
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
        "five4_op": op_val,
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
        meta["target"] = target_id
        meta["five4_target"] = target_id
    if record.supersedes_ids:
        meta["supersedes_ids"] = list(record.supersedes_ids)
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
        if target_note_path:
            lines.append(f"- target: [[{target_note_path}]] (`{target_id}`)")
        else:
            lines.append(f"- target: `{target_id}`")
    for ptr in record.src:
        lines.append(f"- src: [[{ptr.path}]]#L{ptr.line} (`{ptr.msg_id}`, sha256:`{ptr.sha256[:12]}`)")
    body = "\n".join(lines) + "\n"
    post = frontmatter.Post(body, **meta)
    rendered = frontmatter.dumps(post)
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


class DirectMemoryStore:
    """Manages workspace layout for verbatim transcripts, direct summaries,
    relation ledger, revocation policy, and optional long-term-only daily indexes.
    """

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
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.space_id = space_id
        self.session_dir = normalize_rel_path(session_dir)
        self.daily_dir = normalize_rel_path(daily_dir)
        self.digest_dir = normalize_rel_path(digest_dir)
        self.metadata_dir = normalize_rel_path(metadata_dir)
        self.direct_subdir = normalize_rel_path(direct_subdir)
        self.meta_root = safe_resolve_under(self.workspace_dir, f"{self.metadata_dir}/direct_memory")
        self.policy_path = self.meta_root / "policy.json"
        self.relations_path = self.meta_root / "relations.json"

    def ensure_dirs(self) -> None:
        for rel in (
            f"{self.session_dir}/dialog",
            f"{self.digest_dir}/{self.direct_subdir}",
            self.daily_dir,
            f"{self.metadata_dir}/direct_memory",
        ):
            safe_resolve_under(self.workspace_dir, rel).mkdir(parents=True, exist_ok=True)

    @property
    def workspace_fingerprint(self) -> str:
        return sha_text(str(self.workspace_dir).lower())

    @property
    def direct_prefix(self) -> str:
        return f"{self.digest_dir}/{self.direct_subdir}/"

    # ---- Policy / Revocation ---------------------------------------------

    def load_policy(self) -> dict[str, Any]:
        if not self.policy_path.is_file():
            return {
                "schema_version": SCHEMA_VERSION,
                "revoked_sessions": [],
                "revoked_msg_ids": [],
                "revoked_turn_keys": [],
                "revoked_record_ids": [],
                "updated_at": None,
            }
        data = json.loads(self.policy_path.read_text(encoding="utf-8"))
        return {
            "schema_version": data.get("schema_version", SCHEMA_VERSION),
            "revoked_sessions": sorted(set(str(x) for x in data.get("revoked_sessions", []))),
            "revoked_msg_ids": sorted(set(str(x) for x in data.get("revoked_msg_ids", []))),
            "revoked_turn_keys": sorted(set(str(x) for x in data.get("revoked_turn_keys", []))),
            "revoked_record_ids": sorted(set(str(x) for x in data.get("revoked_record_ids", []))),
            "updated_at": data.get("updated_at"),
        }

    def save_policy(self, policy: dict[str, Any]) -> None:
        normalized = {
            "schema_version": SCHEMA_VERSION,
            "revoked_sessions": sorted(set(str(x) for x in policy.get("revoked_sessions", []))),
            "revoked_msg_ids": sorted(set(str(x) for x in policy.get("revoked_msg_ids", []))),
            "revoked_turn_keys": sorted(set(str(x) for x in policy.get("revoked_turn_keys", []))),
            "revoked_record_ids": sorted(set(str(x) for x in policy.get("revoked_record_ids", []))),
            "updated_at": now_iso(),
        }
        atomic_write_json(self.policy_path, normalized)

    def is_turn_revoked(self, session_id: str, msg_id: str, policy: dict[str, Any] | None = None) -> bool:
        pol = policy if policy is not None else self.load_policy()
        return (
            session_id in pol["revoked_sessions"]
            or msg_id in pol["revoked_msg_ids"]
            or f"{session_id}:{msg_id}" in pol["revoked_turn_keys"]
        )

    # ---- Verbatim Transcript Storage -------------------------------------

    def session_rel_path(self, session_id: str) -> str:
        sid = validate_session_id(session_id)
        return normalize_rel_path(f"{self.session_dir}/dialog/{sid}.jsonl")

    def save_verbatim_messages(
        self,
        session_id: str,
        raw_messages: list[dict[str, Any]],
        *,
        default_time: str | None = None,
    ) -> dict[str, Any]:
        """Persist original conversation messages verbatim (append-first, never altering prior facts).

        Matches 3.4.1 session/dialog/<session_id>.jsonl layout so existing ReMe readers work.
        """
        sid = validate_session_id(session_id)
        rel = self.session_rel_path(sid)
        target = safe_resolve_under(self.workspace_dir, rel)
        target.parent.mkdir(parents=True, exist_ok=True)

        existing: list[dict[str, Any]] = []
        if target.is_file():
            for line in target.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        existing.append(obj)
                except ValueError:
                    continue

        sanitized_new = [sanitize_message_for_transcript(m, default_time=default_time) for m in raw_messages]
        by_id: dict[str, dict[str, Any]] = {}
        order_ids: list[str] = []
        for item in existing:
            mid = str(item.get("id") or "")
            if mid and mid not in by_id:
                order_ids.append(mid)
            by_id[mid] = item
        for item in sanitized_new:
            mid = item["id"]
            if mid not in by_id:
                order_ids.append(mid)
            by_id[mid] = item

        merged = sorted(
            by_id.values(),
            key=lambda m: (str(m.get("created_at") or ""), str(m.get("id") or "")),
        )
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
        """Read authorized verbatim user turns chronologically across session/dialog/*.jsonl."""
        dialog_root = safe_resolve_under(self.workspace_dir, f"{self.session_dir}/dialog")
        policy = self.load_policy()
        extra_revoked = set(extra_revoked_ids or ())
        cutoff_dt = parse_aware_time(cutoff_time) if cutoff_time is not None else parse_aware_time(now_iso())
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

        files = sorted(p for p in dialog_root.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".jsonl")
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
            lines = file_path.read_text(encoding="utf-8").splitlines()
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

                role = str(msg.get("role") or "").strip().lower()
                if role != "user":
                    stats["skippedAssistantTurns"] += 1
                    continue

                msg_id = str(msg.get("id") or f"{session_id}-L{line_no}").strip()
                meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}

                # Explicit revocation or withdrawal check.
                is_revoked = (
                    self.is_turn_revoked(session_id, msg_id, policy)
                    or msg_id in extra_revoked
                    or f"{session_id}:{msg_id}" in extra_revoked
                    or session_id in extra_revoked
                    or bool(msg.get("revoked"))
                    or bool(meta.get("revoked"))
                    or bool(meta.get("withdrawn"))
                    or bool(meta.get("denied"))
                )
                if is_revoked:
                    stats["revokedTurns"] += 1
                    continue

                # Explicit permission denial check.
                if msg.get("allowed") is False or msg.get("authorized") is False:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue
                if meta.get("allowed") is False or meta.get("authorized") is False:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                text = _extract_message_text(msg).strip()
                if not text:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                raw_ts = None
                for alias in _TIME_ALIASES:
                    if msg.get(alias):
                        raw_ts = msg[alias]
                        break
                try:
                    spoken_dt = parse_aware_time(raw_ts)
                    raw_known = msg.get("known_at") or meta.get("known_at") or spoken_dt.isoformat()
                    known_dt = parse_aware_time(raw_known)
                    if spoken_dt > known_dt:
                        raise ValueError("known_at before spoken time")
                except ValueError:
                    stats["unauthorizedOrInvalidTurns"] += 1
                    continue

                if spoken_dt > cutoff_dt or known_dt > cutoff_dt:
                    stats["futureTurns"] += 1
                    continue

                turn_domain = str(msg.get("domain") or meta.get("domain") or domain)
                turn_sha = sha_text(f"{session_id}|{line_no}|{msg_id}|{spoken_dt.isoformat()}|{text}")
                turn_obj = AuthorizedTurn(
                    turn_seq=0,
                    session_id=session_id,
                    msg_id=msg_id,
                    path=rel_path,
                    line=line_no,
                    time=spoken_dt.isoformat(),
                    known_at=known_dt.isoformat(),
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
        """Verify that a summary's src pointer matches the exact verbatim line on disk."""
        try:
            target = safe_resolve_under(self.workspace_dir, pointer.path)
        except (ValueError, PermissionError):
            return False
        if not target.is_file():
            return False
        lines = target.read_text(encoding="utf-8").splitlines()
        if pointer.line < 1 or pointer.line > len(lines):
            return False
        try:
            msg = json.loads(lines[pointer.line - 1])
        except ValueError:
            return False
        if not isinstance(msg, dict) or str(msg.get("role") or "").lower() != "user":
            return False
        msg_id = str(msg.get("id") or f"{pointer.session_id}-L{pointer.line}").strip()
        if msg_id != pointer.msg_id:
            return False
        raw_ts = None
        for alias in _TIME_ALIASES:
            if msg.get(alias):
                raw_ts = msg[alias]
                break
        try:
            spoken_iso = parse_aware_time(raw_ts).isoformat()
        except ValueError:
            return False
        text = _extract_message_text(msg).strip()
        expected_sha = sha_text(f"{pointer.session_id}|{pointer.line}|{msg_id}|{spoken_iso}|{text}")
        return expected_sha == pointer.sha256

    # ---- Relation Ledger & Direct Summaries ------------------------------

    def load_relations(self) -> dict[str, Any]:
        if not self.relations_path.is_file():
            return {
                "schema_version": SCHEMA_VERSION,
                "records": [],
                "closed_targets": {},
                "updated_at": None,
            }
        data = json.loads(self.relations_path.read_text(encoding="utf-8"))
        return {
            "schema_version": data.get("schema_version", SCHEMA_VERSION),
            "records": list(data.get("records", [])),
            "closed_targets": dict(data.get("closed_targets", {})),
            "updated_at": data.get("updated_at"),
        }

    def save_relations(self, relations: dict[str, Any]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "records": list(relations.get("records", [])),
            "closed_targets": dict(relations.get("closed_targets", {})),
            "updated_at": now_iso(),
        }
        atomic_write_json(self.relations_path, payload)

    def load_records(self) -> list[DirectRecord]:
        ledger = self.load_relations()
        return [DirectRecord.from_dict(r) for r in ledger["records"]]

    def build_candidate_bank(self, *, policy: dict[str, Any] | None = None) -> CandidateBank:
        """Rebuild CandidateBank from committed non-revoked records, honoring revocation gaps."""
        pol = policy if policy is not None else self.load_policy()
        bank = CandidateBank()
        for rec in self.load_records():
            revoked = rec.revoked or rec.record_id in pol["revoked_record_ids"] or any(
                self.is_turn_revoked(ptr.session_id, ptr.msg_id, pol) for ptr in rec.src
            )
            if revoked:
                # A revoked turn breaks historical candidate chaining to avoid leaking withdrawn state.
                bank.reset_boundary()
                continue
            bank.add(rec)
        return bank

    def commit_records(
        self,
        records: list[DirectRecord],
        *,
        update_daily_index: bool = True,
    ) -> dict[str, Any]:
        """Persist validated five-field DirectRecords as create-only Markdown notes and update relations."""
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
            target_path = existing_by_id[target_id]["note_path"] if target_id and target_id in existing_by_id else None

            # Only persist durable markdown note for substantive operations (skip 'none' noop).
            if op_val != "none":
                abs_note = safe_resolve_under(self.workspace_dir, rec.note_path)
                rendered = render_direct_summary_markdown(rec, target_note_path=target_path)
                create_only_write_text(abs_note, rendered)
                created_paths.append(rec.note_path)
                touched_days.add(parse_aware_time(rec.known_at).date().isoformat())

            # Update program-maintained state on superseded targets (summaries only; never touch transcripts!).
            if op_val in CLOSING_OPERATIONS and target_id is not None and target_id in existing_by_id:
                new_target_status = "superseded" if op_val in {"edit", "replace"} else (
                    "cancelled" if op_val == "cancel" else "dropped"
                )
                existing_by_id[target_id]["status"] = new_target_status
                ledger["closed_targets"][target_id] = {
                    "closed_by": rec.record_id,
                    "op": op_val,
                    "closed_at": rec.known_at,
                }
                superseded_targets.append(target_id)
                self._update_summary_frontmatter_status(existing_by_id[target_id]["note_path"], status=new_target_status)

            rec_dict = rec.to_dict()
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

    def _update_summary_frontmatter_status(
        self,
        note_path: str,
        *,
        status: str | None = None,
        revoked: bool | None = None,
    ) -> bool:
        """Update status/revoked metadata on a managed direct summary ONLY (never transcripts/protected files)."""
        if not note_path.startswith(self.direct_prefix):
            return False
        target = safe_resolve_under(self.workspace_dir, note_path)
        if not target.is_file():
            return False
        post = frontmatter.loads(target.read_text(encoding="utf-8"))
        if post.metadata.get("managed_by") != MANAGED_BY:
            return False
        changed = False
        if status is not None and post.metadata.get("status") != status:
            post.metadata["status"] = status
            changed = True
        if revoked is not None and post.metadata.get("revoked") is not revoked:
            post.metadata["revoked"] = revoked
            changed = True
        if changed:
            rendered = frontmatter.dumps(post)
            if not rendered.endswith("\n"):
                rendered += "\n"
            atomic_write_text(target, rendered)
        return changed

    def propagate_revocations(self, *, update_daily_index: bool = True) -> dict[str, Any]:
        """Propagate policy revocations to managed summaries and optional daily indexes.

        NEVER touches original session/dialog/*.jsonl transcripts or protected files.
        """
        policy = self.load_policy()
        ledger = self.load_relations()
        newly_revoked: list[str] = []
        touched_days: set[str] = set()

        for rec in ledger["records"]:
            rid = rec["record_id"]
            src_revoked = any(
                self.is_turn_revoked(str(p.get("session_id", "")), str(p.get("msg_id", "")), policy)
                for p in rec.get("src", [])
            )
            explicit_revoked = rid in policy["revoked_record_ids"]
            if (src_revoked or explicit_revoked) and (not rec.get("revoked") or rec.get("status") != "revoked"):
                rec["revoked"] = True
                rec["status"] = "revoked"
                newly_revoked.append(rid)
                self._update_summary_frontmatter_status(rec["note_path"], status="revoked", revoked=True)
                try:
                    touched_days.add(parse_aware_time(rec["known_at"]).date().isoformat())
                except ValueError:
                    pass

        if newly_revoked:
            self.save_relations(ledger)

        daily_updates: list[dict[str, Any]] = []
        if update_daily_index and touched_days:
            for day in sorted(touched_days):
                daily_updates.append(self.refresh_daily_index_long_term_only(day))

        return {
            "revoked_records": newly_revoked,
            "daily_updates": daily_updates,
        }

    # ---- Optional Daily Index (Long-Term Summaries ONLY) -----------------

    def refresh_daily_index_long_term_only(self, day: str) -> dict[str, Any]:
        """Refresh daily/<YYYY-MM-DD>.md pointing ONLY to non-revoked long-term summaries.

        - Preserves any handwritten content outside <!-- notes:auto --> ... <!-- /notes:auto -->.
        - NEVER links to standalone session summaries under daily/<YYYY-MM-DD>/*.md.
        """
        # Validate YYYY-MM-DD strictly.
        datetime.strptime(day, "%Y-%m-%d")
        index_rel = normalize_rel_path(f"{self.daily_dir}/{day}.md")
        index_abs = safe_resolve_under(self.workspace_dir, index_rel)

        records = self.load_records()
        day_records = [
            r
            for r in records
            if not r.revoked
            and r.status != "revoked"
            and r.op[0] != "none"
            and r.note_path.startswith(self.direct_prefix)
            and parse_aware_time(r.known_at).date().isoformat() == day
            and safe_resolve_under(self.workspace_dir, r.note_path).is_file()
        ]

        if not day_records and not index_abs.is_file():
            return {"date": day, "path": index_rel, "count": 0, "created": False, "changed": False}

        if day_records:
            lines = [
                f"- [[{r.note_path}]] item: {r.item} | op: {r.op[0]} | status: {r.status} | {r.text}"
                for r in day_records
            ]
            notes_block = "\n".join(lines)
        else:
            notes_block = "(none)"

        auto_section = f"{_NOTES_OPEN}\n{notes_block}\n{_NOTES_CLOSE}"
        fm_desc = (
            "No long-term summaries today."
            if not day_records
            else f"{len(day_records)} long-term summary pointer(s)."
        )

        existing_text = ""
        if index_abs.is_file():
            existing_text = index_abs.read_text(encoding="utf-8")
            post = frontmatter.loads(existing_text)
            body = post.content or ""
            if _NOTES_OPEN in body and _NOTES_CLOSE in body:
                before = body.split(_NOTES_OPEN, 1)[0]
                after = body.split(_NOTES_CLOSE, 1)[1]
                new_body = before + auto_section + after
            elif body.strip():
                new_body = body.rstrip() + "\n\n" + auto_section + "\n"
            else:
                new_body = auto_section + "\n"
            meta = dict(post.metadata or {})
            meta.setdefault("name", day)
            meta["description"] = fm_desc
            meta["daily_index_mode"] = "long_term_pointers_only"
            was_created = False
        else:
            new_body = auto_section + "\n"
            meta = {
                "name": day,
                "description": fm_desc,
                "daily_index_mode": "long_term_pointers_only",
            }
            was_created = True

        out = frontmatter.Post(new_body, **meta)
        rendered = frontmatter.dumps(out)
        if not rendered.endswith("\n"):
            rendered += "\n"
        changed = (not index_abs.is_file()) or (existing_text != rendered)
        if changed:
            atomic_write_text(index_abs, rendered)
        return {
            "date": day,
            "path": index_rel,
            "count": len(day_records),
            "created": was_created,
            "changed": changed,
            "targets": [r.note_path for r in day_records],
        }


class DirectIngestEngine:
    """High-level coordinator combining verbatim transcript capture, work queue,
    five-field receipt commitment, and optional daily pointer refresh.
    """

    def __init__(self, store: DirectMemoryStore, queue: Any) -> None:
        self.store = store
        self.queue = queue

    def ingest_messages(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        request_id: str | None = None,
        mode: str = "queue_only",
        receipts: dict[str, Any] | list[Any] | None = None,
        extractor: Any = None,
        update_daily_index: bool = True,
        domain: str = "default",
        revoked_ids: list[str] | None = None,
        cutoff_time: str | None = None,
        allow_real_model: bool = False,
    ) -> dict[str, Any]:
        """Persist raw conversation verbatim and either enqueue orders or commit verified receipts.

        NEVER creates standalone session summaries under daily/<date>/<session>.md.
        NEVER invokes a real external LLM unless allow_real_model=True and mode=='llm'.
        """
        if mode == "llm" and not allow_real_model:
            raise PermissionError("REAL_MODEL_DISABLED: real model execution is disabled by default; use queue_only")
        if mode not in {"queue_only", "synthetic", "extractor", "llm"}:
            raise ValueError(f"unsupported ingest mode: {mode!r}")

        self.store.ensure_dirs()
        sid = validate_session_id(session_id)

        # 1. Persist original conversation faithfully (never modified by summaries).
        saved = self.store.save_verbatim_messages(sid, messages)

        # 2. Apply any request-scoped revocations to policy (never mutating transcript).
        if revoked_ids:
            pol = self.store.load_policy()
            for rid in revoked_ids:
                if ":" in str(rid):
                    pol["revoked_turn_keys"].append(str(rid))
                else:
                    pol["revoked_msg_ids"].append(str(rid))
            self.store.save_policy(pol)
            self.store.propagate_revocations(update_daily_index=update_daily_index)

        # 3. Scan authorized user turns for this session (chronologically).
        turns, scan_stats = self.store.scan_authorized_turns(
            include_sessions=[sid],
            cutoff_time=cutoff_time,
            domain=domain,
        )

        enqueued_orders: list[dict[str, Any]] = []
        committed_records: list[dict[str, Any]] = []
        skipped_existing = 0

        for idx, turn in enumerate(turns):
            bank = self.store.build_candidate_bank()
            prior = bank.prior(turn, parse_aware_time(turn.known_at))
            order = self.queue.enqueue_turn(turn, prior, domain=domain, request_id=request_id)
            if order["already_accepted"]:
                skipped_existing += 1
                continue
            enqueued_orders.append(
                {
                    "order_id": order["order_id"],
                    "request_sha256": order["request_sha256"],
                    "turn_key": turn.turn_key,
                    "status": order["status"],
                }
            )

            # In queue_only mode (default), stop here without calling any model!
            if mode == "queue_only":
                continue

            raw_reply = None
            if mode == "synthetic":
                if isinstance(receipts, dict):
                    raw_reply = receipts.get(turn.msg_id) or receipts.get(turn.turn_key) or receipts.get(order["order_id"])
                elif isinstance(receipts, list) and idx < len(receipts):
                    raw_reply = receipts[idx]
            elif mode in {"extractor", "llm"} and callable(extractor):
                raw_reply = extractor(order)

            if raw_reply is not None:
                res = self.queue.submit_receipt(
                    order["order_id"],
                    raw_reply,
                    update_daily_index=update_daily_index,
                    source_mode=mode,
                )
                if not res["ok"]:
                    raise ValueError(f"receipt rejected for order {order['order_id']}: {res['error']}")
                committed_records.extend(res["committed"])

        return {
            "ok": True,
            "session_id": sid,
            "transcript_path": saved["path"],
            "total_messages": saved["total_messages"],
            "appended_messages": saved["appended_messages"],
            "mode": mode,
            "standalone_session_summary_created": False,
            "scan_stats": scan_stats,
            "enqueued_orders": enqueued_orders,
            "skipped_already_accepted": skipped_existing,
            "committed_records": committed_records,
            "queue_stats": self.queue.stats(),
        }
