"""Isolated local CPU fp32 embedding worker process for qwen3-0.6b-v2-mt-mrl.

Launched on-demand by ``SubprocessQwen3Mrl06BBackend`` when the host process
(e.g. ReMe 3.4.1 ``.venv-steno-341``) lacks ``torch``/``transformers``.
Loads sibling modules directly without importing top-level ``reme`` so a minimal
PyTorch/Transformers virtualenv never needs ``agentscope`` or ``zstandard``.
Enforces CPU-only float32 execution (``CUDA_VISIBLE_DEVICES=-1``), 1024-d main index
contract (512 bypass forbidden), offline local files only, and full SHA-256 weight
verification before encoding a single token.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import types
from typing import Any

# Force offline + CPU-only before importing torch/transformers.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _load_sibling_embedder():
    """Load errors/identity/embedder in a synthetic package without executing reme/__init__.py."""
    pkg_dir = Path(__file__).resolve().parent
    pkg_name = "_steno_vm_worker_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg

    for mod_name in ("errors", "identity", "embedder"):
        full_name = f"{pkg_name}.{mod_name}"
        if full_name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(full_name, pkg_dir / f"{mod_name}.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load worker module {mod_name}")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = pkg_name
        sys.modules[full_name] = module
        spec.loader.exec_module(module)

    errors_mod = sys.modules[f"{pkg_name}.errors"]
    embedder_mod = sys.modules[f"{pkg_name}.embedder"]
    return errors_mod.VectorMigrationError, embedder_mod.Qwen3Mrl06BLocalBackend


def _write_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    VectorMigrationError, Qwen3Mrl06BLocalBackend = _load_sibling_embedder()
    backend: Any = None

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = str(req.get("cmd") or "").strip().lower()

            if cmd == "shutdown":
                if backend is not None:
                    backend.close()
                    backend = None
                _write_json({"ok": True, "shutdown": True})
                return 0

            if cmd == "init":
                if backend is not None:
                    backend.close()
                backend = Qwen3Mrl06BLocalBackend(
                    model_path=req.get("model_path"),
                    dimensions=int(req.get("dimensions", 1024)),
                    max_length=int(req.get("max_length", 1024)),
                    device="cpu",
                    allow_gpu=False,
                    dtype=str(req.get("dtype") or "float32"),
                    batch_size=int(req.get("batch_size", 16)),
                    cpu_threads=req.get("cpu_threads"),
                    expected_file_sha256=req.get("expected_file_sha256"),
                )
                identity = backend.initialize()
                expected_fp = req.get("expected_model_fingerprint")
                if expected_fp and identity.model_fingerprint != str(expected_fp):
                    raise VectorMigrationError(
                        "MODEL_FINGERPRINT_MISMATCH",
                        "Worker verified fingerprint does not match requested expected_model_fingerprint",
                        details={
                            "expected": str(expected_fp),
                            "actual": identity.model_fingerprint,
                        },
                    )
                _write_json(
                    {
                        "ok": True,
                        "model_id": identity.model_id,
                        "shared_model_id": identity.shared_model_id,
                        "weights_sha256": identity.weights_sha256,
                        "model_fingerprint": identity.model_fingerprint,
                        "vector_space_id": identity.vector_space_id,
                        "dimensions": identity.dimensions,
                        "device": identity.device,
                        "inference_dtype": identity.inference_dtype,
                    },
                )
                continue

            if cmd == "health":
                _write_json(
                    {
                        "ok": backend is not None,
                        "initialized": backend is not None,
                        "model_fingerprint": backend.identity.model_fingerprint if backend is not None else None,
                    },
                )
                continue

            if cmd == "encode":
                if backend is None:
                    raise VectorMigrationError("WORKER_PROTOCOL_ERROR", "Worker received encode before init")
                texts = req.get("texts")
                if not isinstance(texts, list):
                    raise VectorMigrationError("WORKER_PROTOCOL_ERROR", "encode requires a list of strings in 'texts'")
                is_query = bool(req.get("is_query", False))
                vecs = backend.encode([str(t) for t in texts], is_query=is_query)
                _write_json(
                    {
                        "ok": True,
                        "count": int(vecs.shape[0]),
                        "dimensions": int(vecs.shape[1]),
                        "embeddings": vecs.tolist(),
                    },
                )
                continue

            raise VectorMigrationError("WORKER_PROTOCOL_ERROR", f"Unknown worker command: {cmd!r}")
        except VectorMigrationError as exc:
            _write_json(exc.to_dict())
        except Exception as exc:
            _write_json(
                {
                    "ok": False,
                    "errorCode": "WORKER_PROTOCOL_ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
    if backend is not None:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
