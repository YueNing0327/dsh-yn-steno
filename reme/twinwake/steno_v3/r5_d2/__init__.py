"""Steno 3.5.0 R5 D2_H2 (205-d) Pure-PyTorch Reranker Package.

Strict lazy PyTorch import: importing this package NEVER imports `torch`, ensuring
zero-torch environments running default R4 GBDT never fail on import.
"""
from __future__ import annotations

from .features import (
    D2_EXTRA_NAMES,
    D2_WIDTH,
    EMBED_DIM,
    latest_authorized_evidence_id,
    protect_latest_authorized_in_handoff,
)
from .scorer import (
    D2H2Scorer,
    get_default_d2_h2_scorer,
    reset_d2_h2_scorer_cache,
)
from .weights import (
    D2_H2_SHA256,
    DEFAULT_WEIGHTS_DIR,
    DELTA_SHA256,
    EXPECTED_WEIGHT_SHA256,
    EXPECTED_WEIGHT_SIZES,
    FULL_SHA256,
    PRIOR_SHA256,
    is_r5_d2_available,
    is_torch_available,
    resolve_weights_dir,
    sha256_file,
    verify_weights_dir,
)

__all__ = [
    "D2_EXTRA_NAMES",
    "D2_H2_SHA256",
    "D2_WIDTH",
    "DEFAULT_WEIGHTS_DIR",
    "DELTA_SHA256",
    "EMBED_DIM",
    "EXPECTED_WEIGHT_SHA256",
    "EXPECTED_WEIGHT_SIZES",
    "FULL_SHA256",
    "PRIOR_SHA256",
    "D2H2Scorer",
    "get_default_d2_h2_scorer",
    "is_r5_d2_available",
    "is_torch_available",
    "latest_authorized_evidence_id",
    "protect_latest_authorized_in_handoff",
    "reset_d2_h2_scorer_cache",
    "resolve_weights_dir",
    "sha256_file",
    "verify_weights_dir",
]
