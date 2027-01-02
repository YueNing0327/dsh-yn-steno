"""Weight integrity verification and lazy-torch availability helpers for R5 D2_H2.

Zero third-party imports (no torch, no numpy) so importing this module always succeeds
in minimal / no-torch environments.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Mapping

DEFAULT_WEIGHTS_DIR: Path = Path(__file__).resolve().parent.parent / "weights" / "r5_d2"

PRIOR_SHA256: str = "4e98a581e4cd3a41458aa9b4a1d6d3e8019e71811697998016173f8976aa87bc"
DELTA_SHA256: str = "d0022754c942562b80d1d026e729c66b9abf7e7ec04863e872de26c456acb534"
FULL_SHA256: str = "911262e6b90ce61c9bafbdf71b8b6571b6402a1fbce329551e09e2f3fc58b024"
D2_H2_SHA256: str = "e7928f80629b9e4c7cc26073ecb8990a89c738f8281963a92b96b31b7c6473e7"

EXPECTED_WEIGHT_SHA256: Mapping[str, str] = {
    "prior.pt": PRIOR_SHA256,
    "delta.pt": DELTA_SHA256,
    "full.pt": FULL_SHA256,
    "d2_h2.pt": D2_H2_SHA256,
}

EXPECTED_WEIGHT_SIZES: Mapping[str, int] = {
    "prior.pt": 459_980,
    "delta.pt": 22_344,
    "full.pt": 28_552,
    "d2_h2.pt": 31_624,
}


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_weights_dir(weights_dir: str | Path | None = None) -> Path:
    """Resolve the bundled `r5_d2` weights directory."""
    if weights_dir is None:
        return DEFAULT_WEIGHTS_DIR
    return Path(weights_dir)


def verify_weights_dir(weights_dir: str | Path | None = None) -> dict[str, str]:
    """Fail-closed verification of existence, exact size, and SHA-256 for all 4 `.pt` weights."""
    root = resolve_weights_dir(weights_dir)
    digests: dict[str, str] = {}
    for fname, expected_sha in EXPECTED_WEIGHT_SHA256.items():
        p = root / fname
        if not p.is_file():
            raise ValueError(f"Missing R5 D2_H2 weight file: {p}")
        actual_size = p.stat().st_size
        expected_size = EXPECTED_WEIGHT_SIZES[fname]
        if actual_size != expected_size:
            raise ValueError(
                f"R5 D2_H2 weight size mismatch for {fname}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha:
            raise ValueError(
                f"R5 D2_H2 weight SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        digests[fname] = actual_sha
    return digests


def verify_prior_weight(weights_dir: str | Path | None = None) -> str:
    """Fail-closed verification of existence, exact size, and SHA-256 for `prior.pt` only."""
    root = resolve_weights_dir(weights_dir)
    p = root / "prior.pt"
    if not p.is_file():
        raise ValueError(f"Missing R5 prior.pt weight file: {p}")
    actual_size = p.stat().st_size
    expected_size = EXPECTED_WEIGHT_SIZES["prior.pt"]
    if actual_size != expected_size:
        raise ValueError(
            f"R5 prior.pt weight size mismatch: expected {expected_size}, got {actual_size}"
        )
    actual_sha = sha256_file(p)
    if actual_sha != PRIOR_SHA256:
        raise ValueError(
            f"R5 prior.pt weight SHA-256 mismatch: expected {PRIOR_SHA256}, got {actual_sha}"
        )
    return actual_sha


def is_torch_available() -> bool:
    """Check whether PyTorch is importable without importing it."""
    return importlib.util.find_spec("torch") is not None


def is_prior_available(weights_dir: str | Path | None = None) -> bool:
    """Return True iff PyTorch is installed and bundled `prior.pt` exists."""
    if not is_torch_available():
        return False
    root = resolve_weights_dir(weights_dir)
    return (root / "prior.pt").is_file()


def is_r5_d2_available(weights_dir: str | Path | None = None) -> bool:
    """Return True iff PyTorch is installed and all 4 bundled `.pt` weight files exist."""
    if not is_torch_available():
        return False
    root = resolve_weights_dir(weights_dir)
    return all((root / fname).is_file() for fname in EXPECTED_WEIGHT_SHA256)
