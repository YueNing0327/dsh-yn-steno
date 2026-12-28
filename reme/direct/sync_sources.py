"""Updatable source synchronization script for Steno Direct & Model Adapter.

Copies pure-Python upstream modules from sibling workspace directories:
  - ``backend/steno_direct/`` -> ``reme/direct/_vendor/steno_direct/``
  - ``model-adapter/steno_model_adapter/`` -> ``reme/direct/_vendor/steno_model_adapter/``

Usage (from repo root or with repo on PYTHONPATH):
  python -m reme.direct.sync_sources --check
  python -m reme.direct.sync_sources --sync
  python -m reme.direct.sync_sources --sync --dry-run

Safety:
- Read-only against upstream source directories; only writes under
  ``reme/direct/_vendor/``.
- Emits deterministic SHA-256 checksums in ``SYNC_MANIFEST.json`` so drift can
  be detected cleanly before updating.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Any

_BACKEND_FILES = (
    "models.py",
    "ingest.py",
    "queue.py",
    "reextract.py",
)

_MODEL_ADAPTER_FILES = (
    "__init__.py",
    "errors.py",
    "resolver.py",
    "prompt.py",
    "extractor.py",
    "integration.py",
)

_STENO_DIRECT_VENDOR_INIT = '''"""Vendored core modules synced from ``backend/steno_direct`` via ``reme.direct.sync_sources``."""

from .ingest import DirectIngestEngine, DirectMemoryStore
from .models import (
    MANAGED_BY,
    OPERATIONS,
    POLICY_NAME,
    SCHEMA_VERSION,
    SOURCE_ORIGIN,
    AuthorizedTurn,
    DirectRecord,
    SourcePointer,
)
from .queue import DirectWorkQueue
from .reextract import ReextractService

__all__ = [
    "MANAGED_BY",
    "OPERATIONS",
    "POLICY_NAME",
    "SCHEMA_VERSION",
    "SOURCE_ORIGIN",
    "AuthorizedTurn",
    "DirectRecord",
    "SourcePointer",
    "DirectMemoryStore",
    "DirectIngestEngine",
    "DirectWorkQueue",
    "ReextractService",
]
'''

_VENDOR_ROOT_INIT = '''"""Vendored upstream packages synchronized by ``reme.direct.sync_sources``."""
'''


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _normalize_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def default_paths() -> tuple[Path, Path, Path]:
    """Return (vendor_root, default_backend_src, default_adapter_src)."""
    direct_dir = Path(__file__).resolve().parent
    repo_root = direct_dir.parents[1]
    workspace_parent = repo_root.parent
    return (
        direct_dir / "_vendor",
        workspace_parent / "backend" / "steno_direct",
        workspace_parent / "model-adapter" / "steno_model_adapter",
    )


def _plan_entries(
    *,
    vendor_root: Path,
    backend_src: Path,
    adapter_src: Path,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    specs = (
        ("steno_direct", backend_src, _BACKEND_FILES),
        ("steno_model_adapter", adapter_src, _MODEL_ADAPTER_FILES),
    )
    for pkg_name, src_dir, files in specs:
        for rel in files:
            src_path = src_dir / rel
            dst_path = vendor_root / pkg_name / rel
            entries.append(
                {
                    "package": pkg_name,
                    "file": rel,
                    "src": src_path,
                    "dst": dst_path,
                    "dst_rel": f"{pkg_name}/{rel}",
                }
            )
    return entries


def sync_sources(
    *,
    vendor_root: Path | None = None,
    backend_src: Path | None = None,
    adapter_src: Path | None = None,
    check_only: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Synchronize or verify vendored upstream modules against source directories."""
    def_vendor, def_backend, def_adapter = default_paths()
    v_root = (vendor_root or def_vendor).resolve()
    b_src = (backend_src or def_backend).resolve()
    a_src = (adapter_src or def_adapter).resolve()

    plan = _plan_entries(vendor_root=v_root, backend_src=b_src, adapter_src=a_src)
    missing_sources: list[str] = []
    drifted: list[str] = []
    updated: list[str] = []
    manifest_files: dict[str, dict[str, Any]] = {}

    for item in plan:
        src_path: Path = item["src"]
        dst_path: Path = item["dst"]
        dst_rel: str = item["dst_rel"]
        if not src_path.is_file():
            missing_sources.append(f"{item['package']}/{item['file']}")
            continue
        src_bytes = _normalize_newlines(src_path.read_bytes())
        src_sha = _sha256_bytes(src_bytes)
        dst_sha = _sha256_bytes(_normalize_newlines(dst_path.read_bytes())) if dst_path.is_file() else None
        manifest_files[dst_rel] = {
            "package": item["package"],
            "file": item["file"],
            "sha256": src_sha,
            "bytes": len(src_bytes),
        }
        if dst_sha != src_sha:
            drifted.append(dst_rel)
            if not check_only and not dry_run:
                _atomic_write_bytes(dst_path, src_bytes)
                updated.append(dst_rel)

    if missing_sources:
        return {
            "ok": False,
            "error": f"Missing upstream source file(s): {', '.join(missing_sources)}",
            "missing_sources": missing_sources,
            "drifted": drifted,
            "updated": updated,
        }

    if not check_only and not dry_run:
        _atomic_write_bytes(v_root / "__init__.py", _VENDOR_ROOT_INIT.encode("utf-8"))
        _atomic_write_bytes(v_root / "steno_direct" / "__init__.py", _STENO_DIRECT_VENDOR_INIT.encode("utf-8"))
        manifest = {
            "schema": "steno-direct-vendor-manifest-v1",
            "packages": {
                "steno_direct": list(_BACKEND_FILES),
                "steno_model_adapter": list(_MODEL_ADAPTER_FILES),
            },
            "files": manifest_files,
        }
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _atomic_write_bytes(v_root / "SYNC_MANIFEST.json", manifest_bytes)

    return {
        "ok": (not drifted) if check_only else True,
        "check_only": check_only,
        "dry_run": dry_run,
        "total_files": len(manifest_files),
        "drifted": drifted,
        "updated": updated,
        "manifest_path": str(v_root / "SYNC_MANIFEST.json"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync or check vendored steno_direct and steno_model_adapter sources.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify vendored copies match upstream sources.")
    mode.add_argument("--sync", action="store_true", help="Copy updated upstream files into reme/direct/_vendor/.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned updates without writing.")
    parser.add_argument("--backend-src", type=Path, default=None, help="Override path to backend/steno_direct.")
    parser.add_argument("--adapter-src", type=Path, default=None, help="Override path to model-adapter/steno_model_adapter.")
    args = parser.parse_args(argv)

    result = sync_sources(
        backend_src=args.backend_src,
        adapter_src=args.adapter_src,
        check_only=args.check,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
