"""Offline-first durable work queue for five-field direct extraction orders.

- Default mode NEVER invokes any external LLM.
- Orders are addressed deterministically by request_sha256 / order_id.
- Submitting a receipt validates all five fields atomically; rejection never partially
  commits and permits at most ONE explicit correction=True retry (matching d12p contract).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ingest import (
    DirectMemoryStore,
    build_five_field_order_payload,
    validate_and_materialize_actions,
)
from .models import (
    SCHEMA_VERSION,
    AuthorizedTurn,
    DirectRecord,
    atomic_write_json,
    digest,
    now_iso,
    safe_resolve_under,
    sha_text,
)


class DirectWorkQueue:
    """Persistent per-space work queue under metadata/direct_memory/queue/."""

    def __init__(self, store: DirectMemoryStore) -> None:
        self.store = store
        self.queue_root = self.store.meta_root / "queue"
        self.orders_dir = self.queue_root / "orders"
        self.receipts_dir = self.queue_root / "receipts"
        self.index_path = self.queue_root / "index.json"

    def ensure_dirs(self) -> None:
        self.orders_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"schema_version": SCHEMA_VERSION, "orders": {}, "updated_at": None}
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        return {
            "schema_version": data.get("schema_version", SCHEMA_VERSION),
            "orders": dict(data.get("orders", {})),
            "updated_at": data.get("updated_at"),
        }

    def _save_index(self, index: dict[str, Any]) -> None:
        self.ensure_dirs()
        index["updated_at"] = now_iso()
        atomic_write_json(self.index_path, index)

    def _order_path(self, order_id: str) -> Path:
        if not order_id or "/" in order_id or "\\" in order_id or ".." in order_id:
            raise ValueError(f"invalid order_id: {order_id!r}")
        return safe_resolve_under(self.store.workspace_dir, f"{self.store.metadata_dir}/direct_memory/queue/orders/{order_id}.json")

    def _receipt_path(self, order_id: str) -> Path:
        if not order_id or "/" in order_id or "\\" in order_id or ".." in order_id:
            raise ValueError(f"invalid order_id: {order_id!r}")
        return safe_resolve_under(self.store.workspace_dir, f"{self.store.metadata_dir}/direct_memory/queue/receipts/{order_id}.json")

    def enqueue_turn(
        self,
        turn: AuthorizedTurn,
        prior: dict[str, DirectRecord],
        *,
        domain: str = "default",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently enqueue one verified five-field extraction order (zero model calls)."""
        self.ensure_dirs()
        built = build_five_field_order_payload(turn, prior, domain=domain)
        req_sha = built["request_sha256"]
        order_id = f"ord_{req_sha[:24]}"
        order_path = self._order_path(order_id)
        index = self._load_index()

        if order_path.is_file():
            existing = json.loads(order_path.read_text(encoding="utf-8"))
            existing_status = existing.get("status", "pending")
            return {
                **existing,
                "already_exists": True,
                "already_accepted": existing_status == "accepted",
            }

        order = {
            "schema_version": SCHEMA_VERSION,
            "order_id": order_id,
            "request_sha256": req_sha,
            "request_id": request_id,
            "domain": domain,
            "status": "pending",
            "revision": 0,
            "max_revisions": 1,
            "last_error": None,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "turn": turn.to_dict(),
            "prior": {alias: rec.to_dict() for alias, rec in prior.items()},
            "payload": built["payload"],
            "authority": built["authority"],
            "committed_record_ids": [],
        }
        atomic_write_json(order_path, order)
        index["orders"][order_id] = {
            "order_id": order_id,
            "request_sha256": req_sha,
            "session_id": turn.session_id,
            "msg_id": turn.msg_id,
            "turn_key": turn.turn_key,
            "known_at": turn.known_at,
            "status": "pending",
            "revision": 0,
            "created_at": order["created_at"],
            "updated_at": order["updated_at"],
        }
        self._save_index(index)
        return {**order, "already_exists": False, "already_accepted": False}

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        path = self._order_path(order_id)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list_orders(self, *, status: str = "all", limit: int = 50) -> list[dict[str, Any]]:
        index = self._load_index()
        rows = list(index["orders"].values())
        if status and status != "all":
            rows = [r for r in rows if r.get("status") == status]
        rows.sort(key=lambda r: (str(r.get("known_at") or ""), str(r.get("order_id") or "")))
        return rows[: max(1, min(int(limit), 500))]

    def stats(self) -> dict[str, int]:
        index = self._load_index()
        counts = {"total": 0, "pending": 0, "accepted": 0, "rejected": 0, "revoked": 0}
        for row in index["orders"].values():
            counts["total"] += 1
            st = str(row.get("status") or "pending")
            if st in counts:
                counts[st] += 1
        return counts

    def submit_receipt(
        self,
        order_id: str,
        response_payload: Any,
        *,
        correction: bool = False,
        update_daily_index: bool = True,
        source_mode: str = "synthetic",
    ) -> dict[str, Any]:
        """Validate and apply a five-field receipt for an order.

        - Rejection commits zero records and increments revision.
        - A rejected order requires explicit correction=True and allows at most 1 correction.
        - Revoked source turns are rejected fail-closed.
        """
        order = self.get_order(order_id)
        if order is None:
            return {"ok": False, "errorCode": "ORDER_NOT_FOUND", "error": f"order not found: {order_id}"}

        current_status = order.get("status")
        if current_status == "accepted":
            return {
                "ok": True,
                "already_accepted": True,
                "order_id": order_id,
                "status": "accepted",
                "committed": order.get("committed_record_ids", []),
            }
        if current_status == "revoked":
            return {"ok": False, "errorCode": "ORDER_REVOKED", "error": "source turn has been revoked"}

        revision = int(order.get("revision", 0))
        if current_status == "rejected":
            if not correction:
                return {
                    "ok": False,
                    "errorCode": "CORRECTION_REQUIRED",
                    "error": "rejected order requires explicit correction=true",
                }
            if revision > int(order.get("max_revisions", 1)):
                return {
                    "ok": False,
                    "errorCode": "MAX_CORRECTIONS_EXCEEDED",
                    "error": "order already exhausted its single allowed correction",
                }
        elif correction:
            return {
                "ok": False,
                "errorCode": "INVALID_CORRECTION",
                "error": "correction=true is only valid for a previously rejected order",
            }

        turn_dict = order["turn"]
        turn = AuthorizedTurn(
            turn_seq=int(turn_dict["turn_seq"]),
            session_id=str(turn_dict["session_id"]),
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

        # Fail-closed live revocation & verbatim source verification before committing.
        if self.store.is_turn_revoked(turn.session_id, turn.msg_id):
            self._mark_order_status(order, "revoked", error="source turn revoked before commit")
            return {"ok": False, "errorCode": "SOURCE_REVOKED", "error": "source turn is revoked"}
        if not self.store.verify_source_pointer(turn.pointer):
            return {
                "ok": False,
                "errorCode": "SOURCE_VERIFICATION_FAILED",
                "error": "transcript source pointer no longer matches verbatim file",
            }

        prior = {alias: DirectRecord.from_dict(rec) for alias, rec in order.get("prior", {}).items()}
        raw_text = (
            response_payload
            if isinstance(response_payload, str)
            else json.dumps(response_payload, ensure_ascii=False)
        )
        response_sha = sha_text(raw_text)

        try:
            records = validate_and_materialize_actions(
                turn=turn,
                prior=prior,
                request_sha256=order["request_sha256"],
                raw_items=response_payload,
                known_at=turn.known_at,
                domain=order.get("domain", "default"),
                digest_dir=self.store.digest_dir,
                direct_subdir=self.store.direct_subdir,
            )
        except ValueError as exc:
            next_rev = revision + 1
            order["revision"] = next_rev
            self._mark_order_status(order, "rejected", error=str(exc))
            self._append_receipt_log(
                order_id,
                {
                    "order_id": order_id,
                    "revision": revision,
                    "status": "rejected",
                    "error": str(exc),
                    "source_mode": source_mode,
                    "response_sha256": response_sha,
                    "at": now_iso(),
                },
            )
            return {
                "ok": False,
                "errorCode": "RECEIPT_REJECTED",
                "error": str(exc),
                "order_id": order_id,
                "status": "rejected",
                "revision": next_rev,
                "can_correct": next_rev <= int(order.get("max_revisions", 1)),
            }

        commit_result = self.store.commit_records(records, update_daily_index=update_daily_index)
        committed_ids = [r.record_id for r in records]
        order["committed_record_ids"] = committed_ids
        self._mark_order_status(order, "accepted", error=None)
        self._append_receipt_log(
            order_id,
            {
                "order_id": order_id,
                "revision": revision,
                "status": "accepted",
                "error": None,
                "source_mode": source_mode,
                "response_sha256": response_sha,
                "committed_record_ids": committed_ids,
                "created_paths": commit_result["created_paths"],
                "entry_sha256": digest([order_id, revision, response_sha, committed_ids]),
                "at": now_iso(),
            },
        )
        return {
            "ok": True,
            "order_id": order_id,
            "status": "accepted",
            "committed": [r.to_dict() for r in records],
            "created_paths": commit_result["created_paths"],
            "superseded_targets": commit_result["superseded_targets"],
            "daily_updates": commit_result["daily_updates"],
        }

    def _mark_order_status(self, order: dict[str, Any], status: str, *, error: str | None) -> None:
        order["status"] = status
        order["last_error"] = error
        order["updated_at"] = now_iso()
        order_id = order["order_id"]
        atomic_write_json(self._order_path(order_id), order)
        index = self._load_index()
        entry = index["orders"].get(order_id, {})
        entry.update(
            {
                "order_id": order_id,
                "request_sha256": order["request_sha256"],
                "session_id": order["turn"]["session_id"],
                "msg_id": order["turn"]["msg_id"],
                "turn_key": order["turn"]["turn_key"],
                "known_at": order["turn"]["known_at"],
                "status": status,
                "revision": order["revision"],
                "updated_at": order["updated_at"],
            }
        )
        index["orders"][order_id] = entry
        self._save_index(index)

    def _append_receipt_log(self, order_id: str, entry: dict[str, Any]) -> None:
        path = self._receipt_path(order_id)
        history: list[dict[str, Any]] = []
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                history = data
        history.append(entry)
        atomic_write_json(path, history)

    def mark_revoked_orders(self) -> list[str]:
        """Mark pending/rejected orders whose source turns are now revoked."""
        policy = self.store.load_policy()
        index = self._load_index()
        marked: list[str] = []
        for order_id, row in list(index["orders"].items()):
            if row.get("status") in {"accepted", "revoked"}:
                continue
            if self.store.is_turn_revoked(str(row.get("session_id", "")), str(row.get("msg_id", "")), policy):
                order = self.get_order(order_id)
                if order is not None:
                    self._mark_order_status(order, "revoked", error="source turn revoked")
                    marked.append(order_id)
        return marked
