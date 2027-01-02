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
    ENV_SINGLE_POOL_PRIOR,
    ENV_SINGLE_POOL_REF_K,
    D2H2Scorer,
    SinglePoolPriorScorer,
    get_default_d2_h2_scorer,
    get_default_single_pool_prior_scorer,
    get_single_pool_ref_k,
    is_single_pool_prior_enabled,
    reset_d2_h2_scorer_cache,
    reset_single_pool_prior_scorer_cache,
)
from .sem_rsa import (
    ENV_SEM_RSA_COS_FLOOR_Q,
    ENV_SEM_RSA_PROTECT_HEAD,
    ENV_SEM_RSA_RERANK,
    ENV_SEM_RSA_TOP_N,
    ENV_SEM_RSA_WEIGHT,
    apply_sem_rsa_rerank,
    sem_rsa_rerank_enabled,
)
from .weights import (
    D2_H2_SHA256,
    DEFAULT_WEIGHTS_DIR,
    DELTA_SHA256,
    EXPECTED_WEIGHT_SHA256,
    EXPECTED_WEIGHT_SIZES,
    FULL_SHA256,
    PRIOR_SHA256,
    is_prior_available,
    is_r5_d2_available,
    is_torch_available,
    resolve_weights_dir,
    sha256_file,
    verify_prior_weight,
    verify_weights_dir,
)

__all__ = [
    "D2_EXTRA_NAMES",
    "D2_H2_SHA256",
    "D2_WIDTH",
    "DEFAULT_WEIGHTS_DIR",
    "DELTA_SHA256",
    "EMBED_DIM",
    "ENV_SINGLE_POOL_PRIOR",
    "ENV_SINGLE_POOL_REF_K",
    "EXPECTED_WEIGHT_SHA256",
    "EXPECTED_WEIGHT_SIZES",
    "FULL_SHA256",
    "PRIOR_SHA256",
    "D2H2Scorer",
    "SinglePoolPriorScorer",
    "get_default_d2_h2_scorer",
    "get_default_single_pool_prior_scorer",
    "get_single_pool_ref_k",
    "is_prior_available",
    "is_r5_d2_available",
    "is_single_pool_prior_enabled",
    "is_torch_available",
    "latest_authorized_evidence_id",
    "protect_latest_authorized_in_handoff",
    "reset_d2_h2_scorer_cache",
    "reset_single_pool_prior_scorer_cache",
    "resolve_weights_dir",
    "sha256_file",
    "verify_prior_weight",
    "verify_weights_dir",
]
