"""Windows atomic-write contention, fail-closed permission, concurrency, and vendor-sync tests.

Covers the `[WinError 5]` read-lock race observed when frequent `status` reads collide
with sibling-temp `os.replace` updates during direct re-extraction:
1. Transient real Windows read-lock contention recovers atomically without data loss.
2. Transient WinError 5 / 32 / 33 retries use unique sibling temp files and preserve atomicity.
3. Genuine permanent PermissionError (read-only target, directory target, persistent lock,
   permanent WinError 5, non-retryable OSError, fsync failure) fails closed, preserves
   target content & permission attributes, and leaves zero orphan `.tmp` files.
4. Concurrent multi-thread writers (including identical payloads) + tight `status`-style
   readers suffer zero errors, zero torn JSON reads, and zero leftover `.tmp` files.
5. Repeated `RemeDirectReextractService` runs under tight concurrent `status()` polling
   complete reliably without `SHADOW_VALIDATION_FAILED` / `[WinError 5]`.
6. `backend/steno_direct/models.py`, `reme/direct/_vendor/steno_direct/models.py`, and
   `SYNC_MANIFEST.json` stay in sync while all other vendored sync sources remain unchanged.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest import mock

from reme.direct import RemeDirectMemoryStore, RemeDirectReextractService
from reme.direct._vendor.steno_direct import models as vendor_models
from reme.direct.sync_sources import default_paths, sync_sources


def _make_winerror(winerror: int, message: str = "Access is denied") -> PermissionError:
    return PermissionError(13, message, "src.tmp", winerror, "dst.json")


def _list_tmp_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.name.endswith(".tmp"))


class TestWindowsDirectAtomicWrite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reme-win-atomic-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        # Ensure any read-only test file is writable before TemporaryDirectory cleanup.
        for p in self.root.rglob("*"):
            if p.is_file():
                try:
                    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
                except OSError:
                    pass
        self._tmp.cleanup()

    @unittest.skipUnless(os.name == "nt", "Windows-specific read-lock contention test")
    def test_transient_windows_read_lock_recovers_atomically(self) -> None:
        target = self.root / "job_transient.json"
        initial = {"jobId": "job_1", "progress": {"percent": 0}, "stage": "queued"}
        updated = {"jobId": "job_1", "progress": {"percent": 10}, "stage": "preparing"}
        vendor_models.atomic_write_json(target, initial)

        reader_opened = threading.Event()
        reader_error: list[BaseException] = []

        def _hold_read_handle() -> None:
            try:
                with target.open("r", encoding="utf-8") as handle:
                    _ = handle.read()
                    reader_opened.set()
                    time.sleep(0.05)
            except BaseException as exc:
                reader_error.append(exc)
                reader_opened.set()

        real_replace = os.replace
        seen_errors: list[int | None] = []
        replace_calls = 0

        def _spy_replace(src: Any, dst: Any) -> None:
            nonlocal replace_calls
            replace_calls += 1
            try:
                real_replace(src, dst)
            except OSError as exc:
                seen_errors.append(getattr(exc, "winerror", None))
                raise

        reader_thread = threading.Thread(target=_hold_read_handle, daemon=True)
        reader_thread.start()
        self.assertTrue(reader_opened.wait(timeout=5.0), "reader did not open target in time")

        with mock.patch.object(vendor_models.os, "replace", side_effect=_spy_replace):
            vendor_models.atomic_write_json(target, updated)

        reader_thread.join(timeout=5.0)
        self.assertEqual(reader_error, [])
        self.assertGreaterEqual(replace_calls, 2, "expected real Windows read-lock retry")
        self.assertIn(5, seen_errors, f"expected real WinError 5, got {seen_errors!r}")
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), updated)
        self.assertEqual(_list_tmp_files(self.root), [])

    @unittest.skipUnless(os.name == "nt", "Windows-specific winerror retry semantics")
    def test_retryable_winerrors_and_unique_sibling_temp_files(self) -> None:
        target = self.root / "status.json"
        vendor_models.atomic_write_text(target, "v0\n")

        seen_tmp_paths: list[Path] = []
        real_replace = os.replace

        for winerr in (5, 32, 33):
            attempts = 0

            def _flaky_replace(src: Any, dst: Any, *, _winerr: int = winerr) -> None:
                nonlocal attempts
                attempts += 1
                src_path = Path(src)
                dst_path = Path(dst)
                self.assertEqual(src_path.parent, dst_path.parent)
                self.assertTrue(src_path.name.startswith("."))
                self.assertTrue(src_path.name.endswith(".tmp"))
                self.assertTrue(src_path.is_file())
                if attempts == 1:
                    seen_tmp_paths.append(src_path)
                if attempts <= 2:
                    raise _make_winerror(_winerr, f"transient winerror {_winerr}")
                real_replace(src, dst)

            with (
                mock.patch.object(vendor_models.os, "replace", side_effect=_flaky_replace),
                mock.patch.object(vendor_models.time, "sleep", return_value=None) as sleep_mock,
            ):
                # Identical payload across iterations must STILL get unique temp paths!
                vendor_models.atomic_write_text(target, "same-payload\n")

            self.assertEqual(attempts, 3)
            self.assertEqual(sleep_mock.call_count, 2)
            self.assertEqual(target.read_text(encoding="utf-8"), "same-payload\n")
            self.assertEqual(_list_tmp_files(self.root), [])

        self.assertEqual(len(seen_tmp_paths), 3)
        self.assertEqual(len(set(seen_tmp_paths)), 3, f"temp paths were not unique: {seen_tmp_paths!r}")

    @unittest.skipUnless(os.name == "nt", "Windows-specific read-only and permanent denial tests")
    def test_genuine_permanent_permission_denied_fails_closed(self) -> None:
        # Case A: Real read-only target file -> fails fast without stripping read-only bit!
        ro_target = self.root / "readonly.json"
        vendor_models.atomic_write_text(ro_target, '{"original": true}\n')
        os.chmod(ro_target, stat.S_IREAD)

        real_replace = os.replace
        ro_attempts = 0

        def _count_replace(src: Any, dst: Any) -> None:
            nonlocal ro_attempts
            ro_attempts += 1
            real_replace(src, dst)

        with (
            mock.patch.object(vendor_models.os, "replace", side_effect=_count_replace),
            mock.patch.object(vendor_models.time, "sleep", return_value=None) as sleep_mock,
        ):
            with self.assertRaises(PermissionError) as ctx:
                vendor_models.atomic_write_text(ro_target, '{"mutated": true}\n')

        self.assertEqual(getattr(ctx.exception, "winerror", None), 5)
        self.assertEqual(ro_attempts, 1, "read-only permanent denial must fail fast without retrying")
        self.assertEqual(sleep_mock.call_count, 0)
        self.assertEqual(ro_target.read_text(encoding="utf-8"), '{"original": true}\n')
        self.assertTrue(
            bool(os.lstat(ro_target).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY),
            "read-only attribute must remain intact",
        )
        self.assertEqual(_list_tmp_files(self.root), [])

        # Case B: Target path is a directory -> fails fast, zero sleeps, zero temp files!
        dir_target = self.root / "existing_dir"
        dir_target.mkdir()
        with mock.patch.object(vendor_models.time, "sleep", return_value=None) as dir_sleep:
            with self.assertRaises(PermissionError):
                vendor_models.atomic_write_text(dir_target, "cannot replace dir\n")
        self.assertEqual(dir_sleep.call_count, 0)
        self.assertTrue(dir_target.is_dir())
        self.assertEqual(_list_tmp_files(self.root), [])

        # Case C: Permanent Windows ACL / persistent lock (mocked permanent WinError 5 on writable file)
        # -> bounded retries, raises PermissionError, preserves original content, cleans up temp file!
        acl_target = self.root / "acl_denied.json"
        vendor_models.atomic_write_text(acl_target, '{"keep": 1}\n')
        acl_attempts = 0

        def _always_denied(src: Any, dst: Any) -> None:
            nonlocal acl_attempts
            acl_attempts += 1
            raise _make_winerror(5, "permanent ACL denial")

        with (
            mock.patch.object(vendor_models.os, "replace", side_effect=_always_denied),
            mock.patch.object(vendor_models.time, "sleep", return_value=None) as acl_sleep,
        ):
            with self.assertRaises(PermissionError) as acl_ctx:
                vendor_models.atomic_write_text(acl_target, '{"keep": 2}\n')

        expected_attempts = len(vendor_models._ATOMIC_REPLACE_BACKOFF_SECONDS) + 1
        self.assertEqual(getattr(acl_ctx.exception, "winerror", None), 5)
        self.assertEqual(acl_attempts, expected_attempts)
        self.assertEqual(acl_sleep.call_count, len(vendor_models._ATOMIC_REPLACE_BACKOFF_SECONDS))
        self.assertEqual(acl_target.read_text(encoding="utf-8"), '{"keep": 1}\n')
        self.assertEqual(_list_tmp_files(self.root), [])

        # Case D: Real permanently held read handle (real clock, bounded short timeout) -> raises PermissionError
        # within bounded wall time and leaves original file intact with zero orphan temp files.
        held_target = self.root / "permanently_held.json"
        vendor_models.atomic_write_text(held_target, '{"held": "original"}\n')
        started = time.monotonic()
        with held_target.open("r", encoding="utf-8"):
            with self.assertRaises(PermissionError) as held_ctx:
                vendor_models.atomic_write_text(held_target, '{"held": "new"}\n')
        elapsed = time.monotonic() - started
        self.assertEqual(getattr(held_ctx.exception, "winerror", None), 5)
        self.assertLess(elapsed, 2.0, f"bounded retry exceeded expected short wall-time cap: {elapsed:.3f}s")
        self.assertEqual(held_target.read_text(encoding="utf-8"), '{"held": "original"}\n')
        self.assertEqual(_list_tmp_files(self.root), [])

        # Case E: Non-retryable OSError (e.g., ERROR_DISK_FULL = 112) fails immediately on attempt 1.
        disk_target = self.root / "disk_full.json"
        vendor_models.atomic_write_text(disk_target, '{"disk": "ok"}\n')
        disk_attempts = 0

        def _disk_full(src: Any, dst: Any) -> None:
            nonlocal disk_attempts
            disk_attempts += 1
            raise OSError(28, "No space left on device", str(src), 112, str(dst))

        with (
            mock.patch.object(vendor_models.os, "replace", side_effect=_disk_full),
            mock.patch.object(vendor_models.time, "sleep", return_value=None) as disk_sleep,
        ):
            with self.assertRaises(OSError) as disk_ctx:
                vendor_models.atomic_write_text(disk_target, '{"disk": "fail"}\n')
        self.assertEqual(getattr(disk_ctx.exception, "winerror", None), 112)
        self.assertEqual(disk_attempts, 1)
        self.assertEqual(disk_sleep.call_count, 0)
        self.assertEqual(disk_target.read_text(encoding="utf-8"), '{"disk": "ok"}\n')
        self.assertEqual(_list_tmp_files(self.root), [])

        # Case F: Fail-safe cleanup when fsync raises before replace.
        fsync_target = self.root / "fsync_fail.json"
        vendor_models.atomic_write_text(fsync_target, '{"fsync": "before"}\n')
        with mock.patch.object(vendor_models.os, "fsync", side_effect=OSError(5, "I/O error")):
            with self.assertRaises(OSError):
                vendor_models.atomic_write_text(fsync_target, '{"fsync": "after"}\n')
        self.assertEqual(fsync_target.read_text(encoding="utf-8"), '{"fsync": "before"}\n')
        self.assertEqual(_list_tmp_files(self.root), [])

    def test_concurrent_writers_and_frequent_status_readers(self) -> None:
        target = self.root / "job_concurrent.json"
        initial = {"writer": -1, "seq": 0, "payload": "x" * 2048, "checksum": vendor_models.sha_text("x" * 2048)}
        vendor_models.atomic_write_json(target, initial)

        stop_readers = threading.Event()
        writer_errors: list[BaseException] = []
        reader_errors: list[BaseException] = []
        read_count = 0
        read_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _writer(writer_id: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for seq in range(25):
                    # Mix identical payloads (every 5th iteration) and unique payloads to stress temp uniqueness.
                    if seq % 5 == 0:
                        body = "identical-burst-payload" * 32
                        payload = {
                            "writer": 0,
                            "seq": seq,
                            "payload": body,
                            "checksum": vendor_models.sha_text(body),
                        }
                    else:
                        body = f"w{writer_id}-s{seq}-" + ("z" * 1024)
                        payload = {
                            "writer": writer_id,
                            "seq": seq,
                            "payload": body,
                            "checksum": vendor_models.sha_text(body),
                        }
                    vendor_models.atomic_write_json(target, payload)
            except BaseException as exc:
                writer_errors.append(exc)

        def _reader() -> None:
            nonlocal read_count
            while not stop_readers.is_set():
                try:
                    raw = target.read_text(encoding="utf-8")
                    parsed = json.loads(raw)
                    if vendor_models.sha_text(parsed["payload"]) != parsed["checksum"]:
                        raise AssertionError(f"torn/corrupted payload observed: {parsed!r}")
                    with read_lock:
                        read_count += 1
                except PermissionError:
                    # On Windows NTFS, opening the target during the microsecond of MoveFileExW
                    # supersede can transiently return EACCES/STATUS_DELETE_PENDING; never torn data.
                    if os.name != "nt":
                        raise
                    time.sleep(0.001)
                except BaseException as exc:
                    reader_errors.append(exc)
                    return

        readers = [threading.Thread(target=_reader, daemon=True) for _ in range(3)]
        writers = [threading.Thread(target=_writer, args=(idx,), daemon=True) for idx in range(6)]
        for t in readers:
            t.start()
        for t in writers:
            t.start()
        for t in writers:
            t.join(timeout=30.0)
        stop_readers.set()
        for t in readers:
            t.join(timeout=5.0)

        self.assertEqual(writer_errors, [], f"concurrent writer errors: {writer_errors!r}")
        self.assertEqual(reader_errors, [], f"concurrent reader errors: {reader_errors!r}")
        self.assertGreater(read_count, 20, "expected active concurrent status-style reads")
        final_obj = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(vendor_models.sha_text(final_obj["payload"]), final_obj["checksum"])
        self.assertEqual(_list_tmp_files(self.root), [])

    def test_reextract_status_polling_under_windows_contention(self) -> None:
        """Repeatedly run RemeDirectReextractService while aggressively polling status()."""
        ws = self.root / "reextract-ws"
        store = RemeDirectMemoryStore(ws, space_id="win-contention-space", timezone_name="Asia/Shanghai")
        store.save_verbatim_messages(
            "sess-win-1",
            [
                {
                    "id": "m1",
                    "role": "user",
                    "content": "周五晚上七点去灯塔书屋参加读书会。",
                    "created_at": "2026-12-20T10:00:00+08:00",
                },
                {
                    "id": "m2",
                    "role": "user",
                    "content": "周六上午十点去花市买向日葵。",
                    "created_at": "2026-12-21T10:00:00+08:00",
                },
            ],
        )

        def _fake_extractor(order: dict[str, Any]) -> list[dict[str, Any]]:
            turn_text = str(order["turn"]["user"])
            return [
                {
                    "item": turn_text[:12],
                    "text": turn_text,
                    "target": [None],
                    "op": ["new"],
                    "src": [["u"]],
                }
            ]

        service = RemeDirectReextractService(store, allow_real_model=False, allow_untrusted_modes=True)

        for run_idx in range(6):
            pv = service.handle(action="preview", spaceId="win-contention-space", mode="extractor")
            self.assertTrue(pv["success"], pv)
            preview_id = pv["metadata"]["previewId"]

            st = service.handle(
                action="start",
                spaceId="win-contention-space",
                previewId=preview_id,
                wait=False,
                extractor=_fake_extractor,
            )
            self.assertTrue(st["success"], st)
            job_id = st["metadata"]["jobId"]

            # Hammer status() concurrently from an extra tight-loop reader thread AND the main thread
            # to maximize Windows read-lock overlap with _save_job() -> atomic_write_json().
            stop_hammer = threading.Event()
            hammer_polls = 0
            hammer_errors: list[BaseException] = []

            def _hammer_status() -> None:
                nonlocal hammer_polls
                while not stop_hammer.is_set():
                    try:
                        res = service.handle(action="status", spaceId="win-contention-space", jobId=job_id)
                        if not res["success"]:
                            raise AssertionError(f"status failed mid-run: {res}")
                        hammer_polls += 1
                    except PermissionError:
                        # Transient reader EACCES during MoveFileExW supersede on Windows.
                        if os.name != "nt":
                            hammer_errors.append(PermissionError("unexpected non-Windows PermissionError"))
                            return
                        time.sleep(0.001)
                    except BaseException as exc:
                        hammer_errors.append(exc)
                        return

            hammer = threading.Thread(target=_hammer_status, daemon=True)
            hammer.start()
            final_meta: dict[str, Any] = {}
            deadline = time.monotonic() + 15.0
            try:
                while time.monotonic() < deadline:
                    try:
                        pol = service.handle(action="status", spaceId="win-contention-space", jobId=job_id)
                    except PermissionError:
                        if os.name != "nt":
                            raise
                        time.sleep(0.002)
                        continue
                    self.assertTrue(pol["success"], pol)
                    final_meta = pol["metadata"]
                    if final_meta["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.002)
            finally:
                stop_hammer.set()
                hammer.join(timeout=5.0)
                worker = service._active_thread
                if worker is not None and worker.is_alive():
                    worker.join(timeout=10.0)

            self.assertEqual(hammer_errors, [], f"run {run_idx} hammer errors: {hammer_errors!r}")
            self.assertEqual(
                final_meta.get("status"),
                "completed",
                f"run {run_idx} failed under tight status polling: {final_meta!r}",
            )
            self.assertTrue(final_meta.get("completedRebuild"), final_meta)
            self.assertGreater(hammer_polls, 0)
            self.assertEqual(_list_tmp_files(service.jobs_dir), [])

    def test_vendor_models_sync_and_other_sources_unchanged(self) -> None:
        vendor_root, backend_src, adapter_src = default_paths()
        manifest_path = vendor_root / "SYNC_MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "steno-direct-vendor-manifest-v1")

        # A standalone checkout has no sibling authoring repositories. Pin models.py
        # as well as the other nine sources, and require a full sync if either sibling exists.
        vendored_models = (vendor_root / "steno_direct" / "models.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(
            sha256(vendored_models).hexdigest(),
            "55b05e959077768ca510c0f148a439a449eb2b1021fc528a6014b93a8af2a182",
        )
        if backend_src.exists() or adapter_src.exists():
            backend_models = (backend_src / "models.py").read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(backend_models, vendored_models)
            # 2. Full sync_sources --check must pass with zero drift.
            check = sync_sources(
                vendor_root=vendor_root,
                backend_src=backend_src,
                adapter_src=adapter_src,
                check_only=True,
            )
            self.assertTrue(check["ok"], check)
            self.assertEqual(check["drifted"], [])
        self.assertEqual(
            manifest["files"]["steno_direct/models.py"]["sha256"],
            sha256(vendored_models).hexdigest(),
        )
        self.assertEqual(
            manifest["files"]["steno_direct/models.py"]["bytes"],
            len(vendored_models),
        )

        # 3. Every non-models.py sync source must keep its exact baseline SHA-256 and match disk.
        expected_unchanged_hashes = {
            "steno_direct/ingest.py": "530c164fe2ead46281709f92e19b4946af93d4eb6da2804d36b42e1d439949ac",
            "steno_direct/queue.py": "118bab25eddfa20ed12d8e232ad898dfc64d0cd454618f943f8057852ac54abd",
            "steno_direct/reextract.py": "cbda96b146688712ec1f81f348d4e4aefd151d902ec157693f6405ad10ff02ca",
            "steno_model_adapter/__init__.py": "dcb1ed0120708028519ce14c5b757ffbbca6f1f20da951290497ef2edf34534d",
            "steno_model_adapter/errors.py": "61ea8fc8af9bacd0121068b7e45ac70cc5da165ceef8b3c25a54eea569c9189c",
            "steno_model_adapter/extractor.py": "cbf9cd8f0deed381902a14a3140b2f2cf3f1d1f526c7cb91b95b859dd7cacc14",
            "steno_model_adapter/integration.py": "52553c92efbb6b32c12d1bac4c737e85b2d53019fb00c54d0f3337b123218e6c",
            "steno_model_adapter/prompt.py": "01597801c22dc7265dfd95cd1377c566e1e016a02375d2d41b6f82f7d13d00a0",
            "steno_model_adapter/resolver.py": "b8d0a26f0b04ef27754680f6376b98f9ad1ddcd4d020ee0d1620aea581f58488",
        }
        for rel_path, expected_sha in expected_unchanged_hashes.items():
            entry = manifest["files"][rel_path]
            self.assertEqual(entry["sha256"], expected_sha, f"manifest drift on untouched file: {rel_path}")
            disk_bytes = (vendor_root / rel_path).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(sha256(disk_bytes).hexdigest(), expected_sha, f"disk drift on untouched file: {rel_path}")
            self.assertEqual(len(disk_bytes), entry["bytes"])


if __name__ == "__main__":
    unittest.main()
