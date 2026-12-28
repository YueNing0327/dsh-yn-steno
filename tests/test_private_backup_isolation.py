"""Targeted regression tests for reextract backup isolation, private list/load guards, and panel filtering.

Covers:
1. New reextract backups use non-exposed zlib-compressed ``blobs/*.bakblob`` (zero ``.md``/``files/``).
2. Byte-exact rollback and automatic mid-swap rollback using ``internal_blob_v2`` while preserving
   protected/handwritten notes and daily handwritten blocks.
3. Fail-closed verification on corrupted blobs, tampered checksums, blob path traversal, and
   protected-file tampering.
4. Full backward compatibility with legacy ``files/`` backups created prior to ``internal_blob_v2``.
5. Compatibility with ``reme.direct.joint`` and ``ReextractLifecycleHook`` contracts.
6. ``ListStep`` and ``LoadStep`` private workspace guards blocking backups (new & legacy), shadow
   workspaces, jobs/previews/queue/vector_backups, ``mem_session``, temp artifacts, and custom
   ``metadata_dir``.
7. ``InitChangesStep`` / ``LocalFileStore`` / ``SearchStep`` never index or return backup/shadow/temp files.
8. ``dsh-memory-panel`` defense-in-depth filtering on ``list``, ``catalog``, ``overview``, ``load``, ``search``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from reme.components.file_chunker import MarkdownFileChunker
from reme.components.file_graph import LocalFileGraph
from reme.components.file_store import LocalFileStore
from reme.components.keyword_index import BM25Index
from reme.components.tokenizer import RegexTokenizer
from reme.core.context import ApplicationContext
from reme.direct._vendor.steno_direct.models import atomic_write_json, sha_file
from reme.direct._vendor.steno_model_adapter.resolver import ExtractionPurpose, ModelResolution
from reme.direct.lifecycle import ReextractLifecycleContext, ReextractLifecycleHook, ReextractLifecycleResult
from reme.direct.reextract import (
    BACKUP_BLOB_SUFFIX,
    BACKUP_FORMAT_INTERNAL_BLOB_V2,
    RemeDirectReextractService,
)
from reme.direct.store import LockedDirectWorkQueue, RemeDirectIngestEngine, RemeDirectMemoryStore
from reme.enumeration import ComponentEnum
from reme.steps.file_io.list import ListStep
from reme.steps.file_io.load import LoadStep
from reme.steps.index.init_changes import InitChangesStep
from reme.steps.index.search import SearchStep

REPO_ROOT = Path(__file__).resolve().parents[1]
PANEL_INDEX_JS = (
    REPO_ROOT / "integrations" / "dsh" / "plugins" / "dsh-memory-panel" / "package" / "lib" / "index.js"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seed_workspace_with_direct_and_protected(ws: Path) -> dict[str, object]:
    """Create a realistic workspace with direct summaries + protected handwritten notes."""
    store = RemeDirectMemoryStore(ws, space_id="ws-alpha", timezone_name="Asia/Shanghai")
    store.ensure_dirs()
    queue = LockedDirectWorkQueue(store)
    engine = RemeDirectIngestEngine(store, queue, allow_untrusted_modes=True)

    # Seed protected/handwritten files that must NEVER be modified by reextract or rollback.
    manual_path = ws / "digest" / "manual-guide.md"
    unsourced_path = ws / "digest" / "direct" / "unsourced-handwritten.md"
    legacy_path = ws / "daily" / "2026-12-20" / "legacy-session.md"
    daily_index_path = ws / "daily" / "2026-12-27.md"

    manual_path.parent.mkdir(parents=True, exist_ok=True)
    unsourced_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    daily_index_path.parent.mkdir(parents=True, exist_ok=True)

    manual_path.write_text(
        "---\nname: manual-guide\ndescription: 手工编写指南\n---\n\n请务必保留这份手工笔记。\n",
        encoding="utf-8",
    )
    unsourced_path.write_text(
        "---\nname: unsourced-handwritten\ndescription: 无源手写随笔\n---\n\n无源手写内容。\n",
        encoding="utf-8",
    )
    legacy_path.write_text(
        "---\nname: legacy-session\ndescription: 旧版会话摘要\nsession_id: old-1\n---\n\n旧摘要。\n",
        encoding="utf-8",
    )
    daily_handwritten_snippet = "这段手写备忘在重整和回滚前后必须完好无损。"
    daily_index_path.write_text(
        f"---\nname: 2026-12-27\ndescription: 当日手写备忘\n---\n\n## 手写区\n{daily_handwritten_snippet}\n",
        encoding="utf-8",
    )

    # Ingest two verbatim turns with initial summaries.
    initial_receipts = {
        "m1": json.dumps(
            [
                {
                    "item": "星海读书会",
                    "text": "星海读书会初版定在云杉书屋二楼。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ],
            ensure_ascii=False,
        ),
        "m2": json.dumps(
            [
                {
                    "item": "山谷徒步",
                    "text": "山谷徒步初版定在周六北门集合。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ],
            ensure_ascii=False,
        ),
    }
    res = engine.ingest_messages(
        session_id="sess-alpha-1",
        messages=[
            {"id": "m1", "role": "user", "content": "星海读书会在云杉书屋二楼办。", "created_at": "2026-12-27T01:00:00+00:00"},
            {"id": "m2", "role": "user", "content": "山谷徒步周六北门集合。", "created_at": "2026-12-27T02:00:00+00:00"},
        ],
        mode="synthetic",
        receipts=initial_receipts,
        update_daily_index=True,
    )
    assert res["ok"], res

    return {
        "store": store,
        "manual_path": manual_path,
        "unsourced_path": unsourced_path,
        "legacy_path": legacy_path,
        "daily_index_path": daily_index_path,
        "handwritten_snippet": daily_handwritten_snippet,
        "protected_hashes": {
            "manual": sha_file(manual_path),
            "unsourced": sha_file(unsourced_path),
            "legacy": sha_file(legacy_path),
        },
        "pre_created_paths": list(res["created_paths"]),
    }


def _snapshot_tree(ws: Path, subdir: str) -> dict[str, bytes]:
    root = ws / subdir
    if not root.is_dir():
        return {}
    out: dict[str, bytes] = {}
    for fp in sorted(root.rglob("*")):
        if fp.is_file():
            out[fp.relative_to(ws).as_posix()] = fp.read_bytes()
    return out


def _make_local_model_resolution() -> ModelResolution:
    return ModelResolution(
        available=True,
        purpose=ExtractionPurpose.REEXTRACT,
        provider_source="reme_as_llm",
        backend="openai",
        model_name="test-local-model",
        endpoint_redacted="http://127.0.0.1:18080/v1",
        is_remote=False,
        is_host_model=False,
        reason="local test model ready",
    )


def _rebuilt_extractor(order: dict) -> str:
    turn_text = str(order.get("turn", {}).get("text") or "")
    if "星海读书会" in turn_text:
        return json.dumps(
            [
                {
                    "item": "星海读书会",
                    "text": "星海读书会重整版改到松风咖啡馆举行。",
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ],
            ensure_ascii=False,
        )
    return json.dumps(
        [
            {
                "item": "山谷徒步",
                "text": "山谷徒步重整版改到周日南门集合。",
                "target": [None],
                "op": ["new"],
                "src": [["u"]],
            }
        ],
        ensure_ascii=False,
    )


class _RecordingLifecycleHook(ReextractLifecycleHook):
    hook_name = "recording_joint_compat_hook"

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def on_preview(self, ctx: ReextractLifecycleContext):
        self.events.append(("on_preview", {"previewId": ctx.preview_id, "turns": ctx.authorized_turns}))
        return ReextractLifecycleResult(ok=True, metadata={"hookChecked": True})

    def prepare_shadow(self, ctx: ReextractLifecycleContext):
        self.events.append(("prepare_shadow", {"shadowDir": str(ctx.shadow_workspace_dir)}))
        return ReextractLifecycleResult(ok=True, state={"shadowChecked": True})

    def prepare_backup(self, ctx: ReextractLifecycleContext):
        self.events.append(
            (
                "prepare_backup",
                {
                    "backupId": ctx.backup_id,
                    "backupDirExists": bool(ctx.backup_dir and ctx.backup_dir.is_dir()),
                    "hasSwapPlan": bool(ctx.swap_plan and "write_files" in ctx.swap_plan),
                },
            )
        )
        return ReextractLifecycleResult(ok=True, state={"backupChecked": True})

    def commit_swap(self, ctx: ReextractLifecycleContext):
        self.events.append(("commit_swap", {"backupId": ctx.backup_id}))
        return ReextractLifecycleResult(ok=True, state={"vectorBackupId": "vecbak-test-1"})

    def pre_rollback(self, ctx: ReextractLifecycleContext):
        self.events.append(
            (
                "pre_rollback",
                {
                    "backupId": ctx.backup_id,
                    "hasSwapPlan": bool(ctx.swap_plan and "write_files" in ctx.swap_plan),
                    "vectorBackupId": ctx.committed_state.get("vectorBackupId"),
                },
            )
        )
        return ReextractLifecycleResult(ok=True)

    def on_rollback(self, ctx: ReextractLifecycleContext):
        self.events.append(("on_rollback", {"backupId": ctx.backup_id, "reason": ctx.reason}))
        return ReextractLifecycleResult(ok=True, state={"vectorRestored": True})


class TestPrivateBackupIsolation(unittest.TestCase):
    """Comprehensive tests for backup isolation, dual-format rollback, list/load guards, and indexing."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_service(
        self,
        store: RemeDirectMemoryStore,
        *,
        allow_untrusted_modes: bool = False,
        lifecycle_hook: ReextractLifecycleHook | None = None,
    ) -> RemeDirectReextractService:
        return RemeDirectReextractService(
            store,
            allow_real_model=False,
            allow_untrusted_modes=allow_untrusted_modes,
            model_resolver=lambda _job_id=None: _make_local_model_resolution(),
            extractor_factory=lambda _job_id=None: _rebuilt_extractor,
            lifecycle_hook=lifecycle_hook,
        )

    def test_new_reextract_backup_uses_internal_blobs_and_restores_byte_exact(self) -> None:
        seeded = _seed_workspace_with_direct_and_protected(self.ws)
        store: RemeDirectMemoryStore = seeded["store"]  # type: ignore[assignment]
        pre_digest = _snapshot_tree(self.ws, "digest")
        pre_daily = _snapshot_tree(self.ws, "daily")
        pre_relations = store.relations_path.read_bytes()

        svc = self._build_service(store)
        pv = svc.handle(action="preview", spaceId="ws-alpha", mode="model", updateDailyIndex=True)
        self.assertTrue(pv["success"], pv)
        self.assertTrue(pv["metadata"]["canStart"])

        st = svc.handle(
            action="start",
            spaceId="ws-alpha",
            previewId=pv["metadata"]["previewId"],
            confirmRealModel=True,
            wait=True,
        )
        self.assertTrue(st["success"], st)
        meta = st["metadata"]
        self.assertEqual(meta["status"], "completed")
        backup_id = str(meta["backupId"])
        job_id = str(meta["jobId"])

        # Verify internal blob format: ZERO files/ subdir and ZERO .md/.txt/.yaml files under backups/!
        bak_dir = self.ws / "metadata" / "direct_memory" / "backups" / backup_id
        self.assertTrue((bak_dir / "manifest.json").is_file())
        self.assertFalse((bak_dir / "files").exists(), "new backups must not materialize raw files/ tree")
        self.assertTrue((bak_dir / "blobs").is_dir())
        blob_files = list((bak_dir / "blobs").iterdir())
        self.assertGreater(len(blob_files), 0)
        self.assertTrue(all(p.name.endswith(BACKUP_BLOB_SUFFIX) for p in blob_files))

        exposed_under_backups = [
            p
            for p in (self.ws / "metadata" / "direct_memory" / "backups").rglob("*")
            if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt", ".yaml", ".yml"}
        ]
        self.assertEqual(exposed_under_backups, [], f"unexpected exposed note files under backups: {exposed_under_backups}")

        # Verify shadow workspace cleaned up.
        shadow_leftovers = list((self.ws / "metadata" / "direct_memory" / "shadow").rglob("*"))
        self.assertEqual(shadow_leftovers, [])

        # Verify manifest metadata.
        manifest = json.loads((bak_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["backupFormat"], BACKUP_FORMAT_INTERNAL_BLOB_V2)
        self.assertEqual(manifest["blobCompression"], "zlib")
        self.assertTrue(manifest.get("postSwapStateDigest"))
        self.assertIsInstance(manifest.get("swapPlan"), dict)

        # Verify protected notes & handwritten daily block intact after rebuild.
        self.assertEqual(sha_file(seeded["manual_path"]), seeded["protected_hashes"]["manual"])  # type: ignore[index]
        self.assertEqual(sha_file(seeded["unsourced_path"]), seeded["protected_hashes"]["unsourced"])  # type: ignore[index]
        self.assertEqual(sha_file(seeded["legacy_path"]), seeded["protected_hashes"]["legacy"])  # type: ignore[index]
        daily_after = seeded["daily_index_path"].read_text(encoding="utf-8")  # type: ignore[union-attr]
        self.assertIn(seeded["handwritten_snippet"], daily_after)  # type: ignore[arg-type]

        # Verify rollback restores exact pre-rebuild bytes and removes newly created files.
        rb = svc.handle(action="rollback", spaceId="ws-alpha", jobId=job_id)
        self.assertTrue(rb["success"], rb)
        self.assertEqual(rb["metadata"]["status"], "rolled_back")
        self.assertGreater(rb["metadata"]["restoredFiles"], 0)
        self.assertGreater(rb["metadata"]["removedNewFiles"], 0)
        self.assertEqual(_snapshot_tree(self.ws, "digest"), pre_digest)
        self.assertEqual(_snapshot_tree(self.ws, "daily"), pre_daily)
        self.assertEqual(store.relations_path.read_bytes(), pre_relations)

    def test_mid_swap_failure_auto_rolls_back_from_internal_blob_backup(self) -> None:
        seeded = _seed_workspace_with_direct_and_protected(self.ws)
        store: RemeDirectMemoryStore = seeded["store"]  # type: ignore[assignment]
        pre_digest = _snapshot_tree(self.ws, "digest")
        pre_daily = _snapshot_tree(self.ws, "daily")

        svc = self._build_service(store, allow_untrusted_modes=True)
        pv = svc.handle(action="preview", spaceId="ws-alpha", mode="model", updateDailyIndex=True)
        self.assertTrue(pv["success"], pv)

        st = svc.handle(
            action="start",
            spaceId="ws-alpha",
            previewId=pv["metadata"]["previewId"],
            confirmRealModel=True,
            wait=True,
            _fail_stage="swap",
        )
        self.assertFalse(st["success"])
        self.assertEqual(st["metadata"]["errorCode"], "SWAP_FAILED_ROLLED_BACK")
        self.assertEqual(_snapshot_tree(self.ws, "digest"), pre_digest)
        self.assertEqual(_snapshot_tree(self.ws, "daily"), pre_daily)

        # Backup created before failed swap must also use internal blob format (zero .md under backups/).
        exposed = [
            p
            for p in (self.ws / "metadata" / "direct_memory" / "backups").rglob("*.md")
            if p.is_file()
        ]
        self.assertEqual(exposed, [])

    def test_tampered_blob_or_traversal_fails_closed_without_touching_live(self) -> None:
        seeded = _seed_workspace_with_direct_and_protected(self.ws)
        store: RemeDirectMemoryStore = seeded["store"]  # type: ignore[assignment]
        svc = self._build_service(store)

        pv = svc.handle(action="preview", spaceId="ws-alpha", mode="model", updateDailyIndex=True)
        st = svc.handle(
            action="start",
            spaceId="ws-alpha",
            previewId=pv["metadata"]["previewId"],
            confirmRealModel=True,
            wait=True,
        )
        self.assertTrue(st["success"], st)
        backup_id = str(st["metadata"]["backupId"])
        job_id = str(st["metadata"]["jobId"])
        bak_dir = self.ws / "metadata" / "direct_memory" / "backups" / backup_id
        manifest_path = bak_dir / "manifest.json"
        orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        post_digest_snap = _snapshot_tree(self.ws, "digest")

        # 1. Corrupt blob bytes -> must fail closed with BACKUP_CORRUPTED and leave live files untouched.
        first_blob = bak_dir / orig_manifest["backedUpFiles"][0]["blob"]
        orig_blob_bytes = first_blob.read_bytes()
        first_blob.write_bytes(b"corrupted-not-zlib")
        rb_corrupt = svc.handle(action="rollback", spaceId="ws-alpha", jobId=job_id)
        self.assertFalse(rb_corrupt["success"])
        self.assertEqual(rb_corrupt["metadata"]["errorCode"], "BACKUP_CORRUPTED")
        self.assertEqual(_snapshot_tree(self.ws, "digest"), post_digest_snap)
        first_blob.write_bytes(orig_blob_bytes)

        # 2. Tamper blob path to escape blobs/ -> must fail closed with BACKUP_CORRUPTED.
        bad_manifest = json.loads(json.dumps(orig_manifest))
        bad_manifest["backedUpFiles"][0]["blob"] = "manifest.json"
        atomic_write_json(manifest_path, bad_manifest)
        rb_escape = svc.handle(action="rollback", spaceId="ws-alpha", jobId=job_id)
        self.assertFalse(rb_escape["success"])
        self.assertEqual(rb_escape["metadata"]["errorCode"], "BACKUP_CORRUPTED")
        self.assertEqual(_snapshot_tree(self.ws, "digest"), post_digest_snap)

        # 3. Restore valid manifest and confirm rollback succeeds cleanly afterward.
        atomic_write_json(manifest_path, orig_manifest)
        rb_ok = svc.handle(action="rollback", spaceId="ws-alpha", jobId=job_id)
        self.assertTrue(rb_ok["success"], rb_ok)

    def test_legacy_files_v1_backup_rollback_remains_compatible(self) -> None:
        seeded = _seed_workspace_with_direct_and_protected(self.ws)
        store: RemeDirectMemoryStore = seeded["store"]  # type: ignore[assignment]
        svc = self._build_service(store)
        svc._ensure_dirs()  # pylint: disable=protected-access

        # Build an authentic legacy v1 backup under backups/<id>/files/<rel>.
        legacy_backup_id = "bak_0123456789abcdef01234567"
        bak_dir = self.ws / "metadata" / "direct_memory" / "backups" / legacy_backup_id
        bak_files = bak_dir / "files"

        old_daily_rel = "daily/2026-12-27.md"
        old_summary_rel = "digest/direct/2026-12-27/legacy-pre-rebuild.md"
        new_summary_rel = "digest/direct/2026-12-27/post-rebuild-new.md"

        old_daily_bytes = b"---\nname: 2026-12-27\n---\n\nOld daily content\r\n"
        old_summary_bytes = "---\nname: legacy-pre-rebuild\n---\n\n旧版备份内容。\n".encode("utf-8")

        (bak_files / old_daily_rel).parent.mkdir(parents=True, exist_ok=True)
        (bak_files / old_daily_rel).write_bytes(old_daily_bytes)
        (bak_files / old_summary_rel).parent.mkdir(parents=True, exist_ok=True)
        (bak_files / old_summary_rel).write_bytes(old_summary_bytes)

        # Simulate post-rebuild live state.
        (self.ws / old_daily_rel).write_text("NEW DAILY CONTENT\n", encoding="utf-8")
        (self.ws / new_summary_rel).parent.mkdir(parents=True, exist_ok=True)
        (self.ws / new_summary_rel).write_text("NEW SUMMARY TO REMOVE\n", encoding="utf-8")
        if (self.ws / old_summary_rel).exists():
            (self.ws / old_summary_rel).unlink()

        legacy_manifest = {
            "schema_version": 1,
            "backupId": legacy_backup_id,
            "jobId": "job_0123456789abcdef01234567",
            "spaceId": "ws-alpha",
            "mode": "model",
            "createdAt": "2026-12-27T08:00:00+00:00",
            "backedUpFiles": [
                {"path": old_daily_rel, "sha256": _sha256_bytes(old_daily_bytes)},
                {"path": old_summary_rel, "sha256": _sha256_bytes(old_summary_bytes)},
            ],
            "createdFiles": [new_summary_rel],
            "protectedManifest": {
                "digest/manual-guide.md": seeded["protected_hashes"]["manual"],  # type: ignore[index]
            },
        }
        atomic_write_json(bak_dir / "manifest.json", legacy_manifest)

        rb = svc.handle(action="rollback", spaceId="ws-alpha", backupId=legacy_backup_id)
        self.assertTrue(rb["success"], rb)
        self.assertEqual(rb["metadata"]["restoredFiles"], 2)
        self.assertEqual(rb["metadata"]["removedNewFiles"], 1)
        self.assertEqual((self.ws / old_daily_rel).read_bytes(), old_daily_bytes)
        self.assertEqual((self.ws / old_summary_rel).read_bytes(), old_summary_bytes)
        self.assertFalse((self.ws / new_summary_rel).exists())
        self.assertEqual(sha_file(seeded["manual_path"]), seeded["protected_hashes"]["manual"])  # type: ignore[index]

    def test_lifecycle_hook_and_joint_module_compatibility(self) -> None:
        # Confirm reme.direct.joint imports cleanly alongside updated reextract.py.
        from reme.direct import joint as joint_mod

        self.assertTrue(hasattr(joint_mod, "JointReextractVectorLifecycleHook"))
        self.assertTrue(hasattr(joint_mod, "JointMigrationConfig"))

        seeded = _seed_workspace_with_direct_and_protected(self.ws)
        store: RemeDirectMemoryStore = seeded["store"]  # type: ignore[assignment]
        hook = _RecordingLifecycleHook()
        svc = self._build_service(store, lifecycle_hook=hook)

        pv = svc.handle(action="preview", spaceId="ws-alpha", mode="model", updateDailyIndex=True)
        self.assertTrue(pv["success"], pv)
        st = svc.handle(
            action="start",
            spaceId="ws-alpha",
            previewId=pv["metadata"]["previewId"],
            confirmRealModel=True,
            wait=True,
        )
        self.assertTrue(st["success"], st)
        job_id = str(st["metadata"]["jobId"])
        backup_id = str(st["metadata"]["backupId"])

        manifest = json.loads(
            (self.ws / "metadata" / "direct_memory" / "backups" / backup_id / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(manifest["backupFormat"], BACKUP_FORMAT_INTERNAL_BLOB_V2)
        self.assertEqual(manifest["lifecycle"]["committed"]["vectorBackupId"], "vecbak-test-1")

        rb = svc.handle(action="rollback", spaceId="ws-alpha", jobId=job_id)
        self.assertTrue(rb["success"], rb)

        event_names = [name for name, _payload in hook.events]
        self.assertEqual(
            event_names,
            ["on_preview", "prepare_shadow", "prepare_backup", "commit_swap", "pre_rollback", "on_rollback"],
        )
        prep_bak = dict(hook.events)["prepare_backup"]
        self.assertTrue(prep_bak["backupDirExists"])
        self.assertTrue(prep_bak["hasSwapPlan"])
        pre_rb = dict(hook.events)["pre_rollback"]
        self.assertTrue(pre_rb["hasSwapPlan"])
        self.assertEqual(pre_rb["vectorBackupId"], "vecbak-test-1")

    def test_list_and_load_steps_block_backups_shadow_jobs_temp_and_custom_metadata(self) -> None:
        async def _run() -> None:
            app_ctx = ApplicationContext(workspace_dir=str(self.ws))
            file_graph = LocalFileGraph(name="default", app_context=app_ctx)
            await file_graph.start()
            app_ctx.components.setdefault(ComponentEnum.FILE_GRAPH, {})["default"] = file_graph
            store = LocalFileStore(name="default", app_context=app_ctx, embedding_store="", file_graph="default")
            await store.start()
            app_ctx.components.setdefault(ComponentEnum.FILE_STORE, {})["default"] = store
            try:
                user_files = {
                    "daily/2026-12-27.md": "# Daily\n",
                    "digest/manual-guide.md": "# Manual\n",
                    "digest/direct/2026-12-27/note-a.md": "# Note A\n",
                    "topics/ref.yaml": "key: value\n",
                }
                private_files = {
                    "metadata/direct_memory/backups/bak_new1234567890123456/manifest.json": '{"backupFormat":"internal_blob_v2"}\n',
                    "metadata/direct_memory/backups/bak_new1234567890123456/blobs/abc.bakblob": "blob",
                    "metadata/direct_memory/backups/bak_old1234567890123456/files/daily/2026-12-27.md": "# Legacy Backup Daily\n",
                    "metadata/direct_memory/backups/bak_old1234567890123456/files/digest/direct/2026-12-27/old.md": "# Legacy Backup Digest\n",
                    "metadata/direct_memory/shadow/job_1234567890123456/workspace/digest/direct/2026-12-27/shadow.md": "# Shadow Note\n",
                    "metadata/direct_memory/shadow/job_1234567890123456/vector_merged_corpus/daily/2026-12-27.md": "# Merged Shadow\n",
                    "metadata/direct_memory/jobs/job_1234567890123456.json": '{"status":"running"}\n',
                    "metadata/direct_memory/previews/prv_1234567890123456.json": '{"previewId":"prv"}\n',
                    "metadata/direct_memory/queue/orders/ord_1.json": '{"status":"pending"}\n',
                    "metadata/direct_memory/relations.json": "{}\n",
                    "metadata/direct_memory/vector_backups/vecbak-1/manifest.json": "{}\n",
                    "mem_session/private.md": "# Private agent session\n",
                    "daily/.2026-12-27.md.9999.tmp": "temp atomic write\n",
                    "daily/partial.tmp": "temp file\n",
                    "digest/.stage-bak/staged.md": "# Staged\n",
                }
                for rel, text in {**user_files, **private_files}.items():
                    fp = self.ws / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(text, encoding="utf-8", newline="\n")

                # 1. Recursive list from root with mtime sort & broad extensions returns ONLY user files.
                list_step = ListStep(app_context=app_ctx, file_store=store)
                await list_step(
                    path="",
                    recursive=True,
                    sort_by="mtime",
                    extensions=["md", "markdown", "txt", "yaml", "yml", "json", "tmp", "bakblob"],
                    limit=5000,
                    include_hidden=True,
                )
                self.assertTrue(list_step.context.response.success)
                self.assertEqual(set(list_step.context.response.metadata["items"]), set(user_files.keys()))

                # 2. Direct list inside metadata/ or backups/ or mem_session/ fails closed.
                for blocked_dir in (
                    "metadata",
                    "metadata/direct_memory",
                    "metadata/direct_memory/backups",
                    "metadata/direct_memory/shadow",
                    "mem_session",
                ):
                    dir_step = ListStep(app_context=app_ctx, file_store=store)
                    await dir_step(path=blocked_dir, recursive=True)
                    self.assertFalse(dir_step.context.response.success, f"list must reject {blocked_dir}")

                # 3. LoadStep rejects every private/backup/shadow/job/temp path, allows normal user notes.
                for priv_rel in private_files:
                    ld = LoadStep(app_context=app_ctx, file_store=store)
                    await ld(path=priv_rel)
                    self.assertFalse(ld.context.response.success, f"load must reject {priv_rel}")

                for user_rel, expected_text in user_files.items():
                    ld = LoadStep(app_context=app_ctx, file_store=store)
                    await ld(path=user_rel)
                    self.assertTrue(ld.context.response.success, f"load must allow {user_rel}")
                    self.assertEqual(ld.context.response.answer, expected_text)

                # 4. ListStep also honors _allowed_paths.
                scoped_step = ListStep(app_context=app_ctx, file_store=store)
                await scoped_step(path="", recursive=True, _allowed_paths=["digest/manual-guide.md"])
                self.assertTrue(scoped_step.context.response.success)
                self.assertEqual(scoped_step.context.response.metadata["items"], ["digest/manual-guide.md"])

                # 5. Custom metadata_dir is also respected by ListStep and LoadStep.
                custom_ctx = ApplicationContext(workspace_dir=str(self.ws), metadata_dir="custom_meta")
                custom_graph = LocalFileGraph(name="default", app_context=custom_ctx)
                await custom_graph.start()
                custom_ctx.components.setdefault(ComponentEnum.FILE_GRAPH, {})["default"] = custom_graph
                custom_store = LocalFileStore(
                    name="default",
                    app_context=custom_ctx,
                    embedding_store="",
                    file_graph="default",
                )
                await custom_store.start()
                try:
                    custom_backup = self.ws / "custom_meta" / "direct_memory" / "backups" / "bak_c1" / "files" / "daily" / "c.md"
                    custom_backup.parent.mkdir(parents=True, exist_ok=True)
                    custom_backup.write_text("# Custom Meta Backup\n", encoding="utf-8")

                    c_list = ListStep(app_context=custom_ctx, file_store=custom_store)
                    await c_list(path="", recursive=True, extensions=["md"])
                    self.assertTrue(c_list.context.response.success)
                    self.assertNotIn(
                        "custom_meta/direct_memory/backups/bak_c1/files/daily/c.md",
                        c_list.context.response.metadata["items"],
                    )
                    c_load = LoadStep(app_context=custom_ctx, file_store=custom_store)
                    await c_load(path="custom_meta/direct_memory/backups/bak_c1/files/daily/c.md")
                    self.assertFalse(c_load.context.response.success)
                finally:
                    await custom_store.close()
                    await custom_graph.close()
            finally:
                await store.close()
                await file_graph.close()

        asyncio.run(_run())

    def test_indexing_and_search_never_polluted_by_backups_shadow_or_temp(self) -> None:
        async def _run() -> None:
            app_ctx = ApplicationContext(workspace_dir=str(self.ws))
            tokenizer = RegexTokenizer(name="default", app_context=app_ctx)
            keyword_index = BM25Index(name="default", app_context=app_ctx, tokenizer="default")
            file_graph = LocalFileGraph(name="default", app_context=app_ctx)
            chunker = MarkdownFileChunker(name="markdown", app_context=app_ctx, supported_extensions=["md"])
            file_store = LocalFileStore(
                name="default",
                app_context=app_ctx,
                embedding_store="",
                keyword_index="default",
                file_graph="default",
            )
            app_ctx.components[ComponentEnum.TOKENIZER] = {"default": tokenizer}
            app_ctx.components[ComponentEnum.KEYWORD_INDEX] = {"default": keyword_index}
            app_ctx.components[ComponentEnum.FILE_GRAPH] = {"default": file_graph}
            app_ctx.components[ComponentEnum.FILE_CHUNKER] = {"markdown": chunker}
            app_ctx.components[ComponentEnum.FILE_STORE] = {"default": file_store}

            for comp in (tokenizer, keyword_index, file_graph, file_store):
                await comp.start()
            try:
                live_token = "LIVE_USER_MEMORY_TOKEN_AAA111"
                backup_token = "BACKUP_ONLY_POLLUTION_SENTINEL_ZZZ999"

                (self.ws / "digest" / "direct" / "2026-12-27").mkdir(parents=True, exist_ok=True)
                (self.ws / "digest" / "direct" / "2026-12-27" / "live.md").write_text(
                    f"---\nname: live\ndescription: live note\n---\n\n{live_token}\n",
                    encoding="utf-8",
                )
                # Seed legacy backup, shadow workspace, and temp files with the sentinel token.
                for bad_rel in (
                    "metadata/direct_memory/backups/bak_old/files/digest/direct/2026-12-27/old.md",
                    "metadata/direct_memory/shadow/job_1/workspace/digest/direct/2026-12-27/shadow.md",
                    "daily/.2026-12-27.md.1234.tmp",
                ):
                    fp = self.ws / bad_rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(f"---\nname: bad\n---\n\n{backup_token}\n", encoding="utf-8")

                init_step = InitChangesStep(
                    app_context=app_ctx,
                    monitor_type="file_store",
                    monitor_name="default",
                    dispatch_steps=[{"backend": "update_index_step", "persist": True}],
                )
                await init_step(file_store="default", watch_dirs=["daily_dir", "digest_dir"], watch_suffixes=["md"])

                indexed_paths = sorted(node.path for node in await file_store.get_nodes())
                self.assertEqual(indexed_paths, ["digest/direct/2026-12-27/live.md"])

                search_bad = SearchStep(app_context=app_ctx, file_store=file_store)
                await search_bad(query=backup_token, limit=10)
                self.assertTrue(search_bad.context.response.success)
                self.assertEqual(search_bad.context.response.metadata.get("results", []), [])
                self.assertNotIn(backup_token, str(search_bad.context.response.answer))

                search_good = SearchStep(app_context=app_ctx, file_store=file_store)
                await search_good(query=live_token, limit=10)
                self.assertTrue(search_good.context.response.success)
                self.assertIn(live_token, str(search_good.context.response.answer))
            finally:
                for comp in (file_store, file_graph, keyword_index, tokenizer):
                    await comp.close()

        asyncio.run(_run())

    def test_dsh_memory_panel_filters_and_blocks_internal_paths(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available on PATH")

        script = r"""
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const mod = await import(pathToFileURL(process.argv[1]).href);
const wsDir = process.argv[2];

mkdirSync(join(wsDir, 'daily'), { recursive: true });
mkdirSync(join(wsDir, 'digest', 'direct', '2026-12-27'), { recursive: true });
mkdirSync(join(wsDir, 'metadata', 'direct_memory', 'backups', 'bak_1', 'files', 'daily'), { recursive: true });
writeFileSync(join(wsDir, 'daily', '2026-12-27.md'), '---\nname: 2026-12-27\n---\n\nLive daily.\n', 'utf8');
writeFileSync(join(wsDir, 'digest', 'manual-guide.md'), '---\nname: manual-guide\n---\n\nManual.\n', 'utf8');
writeFileSync(
  join(wsDir, 'metadata', 'direct_memory', 'backups', 'bak_1', 'files', 'daily', '2026-12-27.md'),
  '---\nname: 2026-12-27\n---\n\nBackup copy.\n',
  'utf8',
);

const poisonedItems = [
  'daily/2026-12-27.md',
  'digest/manual-guide.md',
  'metadata/direct_memory/backups/bak_1/files/daily/2026-12-27.md',
  'metadata/direct_memory/backups/bak_1/files/digest/direct/2026-12-27/a.md',
  'metadata/direct_memory/shadow/job_1/workspace/digest/direct/2026-12-27/s.md',
  'metadata/direct_memory/jobs/job_1.json',
  'custom_meta/direct_memory/backups/bak_2/files/daily/2026-12-27.md',
  'mem_session/private.md',
  'session/dialog/s1.md',
  '.reme/internal.md',
  'daily/.2026-12-27.md.9999.tmp',
  'digest/.stage-bak/temp.md',
];

let loadCalls = 0;
const space = {
  id: 'ws-alpha',
  name: 'Alpha',
  endpoint: 'http://127.0.0.1:51234',
  memoryDir: wsDir,
  client: {
    async request(job, payload) {
      if (job === 'list') {
        return { ok: true, status: 200, answer: '', metadata: { items: poisonedItems }, error: '' };
      }
      if (job === 'load') {
        loadCalls += 1;
        return { ok: true, status: 200, answer: 'content', metadata: { path: payload.path }, error: '' };
      }
      if (job === 'search') {
        return {
          ok: true,
          status: 200,
          answer: 'hit',
          metadata: {
            results: [
              { path: 'digest/manual-guide.md', score: 0.9 },
              { path: 'metadata/direct_memory/backups/bak_1/files/daily/2026-12-27.md', score: 0.8 },
            ],
          },
          error: '',
        };
      }
      return { ok: true, status: 200, answer: 'ok', metadata: {}, error: '' };
    },
  },
};

const registry = {
  list: () => [space],
  get: (id) => (id === 'ws-alpha' ? space : null),
};

const logic = mod.createGatewayLogic(registry);

// 1. list() strips all internal/backup/shadow/temp items.
const listRes = await logic.list({ space: 'ws-alpha' });
assert.equal(listRes.ok, true);
assert.deepEqual([...listRes.files].sort(), ['daily/2026-12-27.md', 'digest/manual-guide.md']);

// 2. catalog() & overview() strip all internal/backup/shadow/temp items and never create metadata buckets.
const catRes = await logic.catalog({ space: 'ws-alpha' });
assert.equal(catRes.ok, true);
assert.deepEqual([...catRes.files].sort(), ['daily/2026-12-27.md', 'digest/manual-guide.md']);
assert.equal(catRes.overview.totalFiles, 2);
assert.equal(
  catRes.overview.buckets.some((b) => String(b.name).includes('metadata') || String(b.name).includes('backups')),
  false,
);

// 3. load() rejects all internal/backup/shadow/temp paths with 403 and ZERO backend calls.
const loadCallsBefore = loadCalls;
for (const badPath of poisonedItems.slice(2)) {
  const res = await logic.load({ space: 'ws-alpha', path: badPath });
  assert.equal(res.ok, false, `panel load must reject ${badPath}`);
}
assert.equal(loadCalls, loadCallsBefore, 'blocked internal load must not invoke backend');

// 4. load() still allows valid user note.
const goodLoad = await logic.load({ space: 'ws-alpha', path: 'digest/manual-guide.md' });
assert.equal(goodLoad.ok, true);
assert.equal(loadCalls, loadCallsBefore + 1);

// 5. search() filters any leaked internal path from metadata.results.
const searchRes = await logic.search({ space: 'ws-alpha', query: 'manual' });
assert.equal(searchRes.ok, true);
assert.deepEqual(searchRes.metadata.results.map((r) => r.path), ['digest/manual-guide.md']);

console.log('PANEL_ISOLATION_OK');
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", script, str(PANEL_INDEX_JS), str(self.ws)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("PANEL_ISOLATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
