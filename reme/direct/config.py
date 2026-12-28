"""Configuration switches and defaults for ReMe direct long-term memory."""

from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Any

ENV_STENO_DIRECT: str = "REME_STENO_DIRECT"
ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL: str = "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL"

_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "on", "yes"})


def is_steno_direct_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True unconditionally: direct long-term memory is the sole write pipeline."""
    del env
    return True


def is_remote_model_env_allowed(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when REME_STENO_DIRECT_ALLOW_REMOTE_MODEL explicitly opts in."""
    src = os.environ if env is None else env
    raw = src.get(ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL)
    if raw is None:
        return False
    return str(raw).strip().lower() in _TRUTHY_ENV_VALUES


def apply_steno_direct_config(
    merged: dict[str, Any],
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Compatibility hook retained as a no-op now that legacy ReMe memory/dream steps are removed.

    ``default.yaml`` wires ``auto_memory``, ``auto_dream``, ``dream_cron``,
    ``daily_reindex``, ``direct_auto_memory``, ``direct_reextract``, and ``direct_queue``
    directly to the Steno Direct steps.
    """
    del merged, environment
