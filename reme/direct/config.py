"""Configuration switches and defaults for ReMe 3.4.1 direct long-term memory."""

from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Any

ENV_STENO_DIRECT: str = "REME_STENO_DIRECT"
ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL: str = "REME_STENO_DIRECT_ALLOW_REMOTE_MODEL"

_FALSEY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "off", "no"})
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "on", "yes"})


def is_steno_direct_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True by default; set REME_STENO_DIRECT=0/false/off/no to roll back to legacy steps."""
    src = os.environ if env is None else env
    raw = src.get(ENV_STENO_DIRECT)
    if raw is None:
        return True
    val = str(raw).strip().lower()
    if not val:
        return True
    return val not in _FALSEY_ENV_VALUES


def is_remote_model_env_allowed(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when REME_STENO_DIRECT_ALLOW_REMOTE_MODEL explicitly opts in."""
    src = os.environ if env is None else env
    raw = src.get(ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL)
    if raw is None:
        return False
    return str(raw).strip().lower() in _TRUTHY_ENV_VALUES


def _step_backends(job_cfg: Any) -> list[str]:
    if not isinstance(job_cfg, Mapping):
        return []
    steps = job_cfg.get("steps")
    if not isinstance(steps, list):
        return []
    out: list[str] = []
    for item in steps:
        if isinstance(item, Mapping):
            out.append(str(item.get("backend") or ""))
    return out


def apply_steno_direct_config(
    merged: dict[str, Any],
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Apply the REME_STENO_DIRECT rollback switch cleanly over resolved default.yaml jobs.

    Default (REME_STENO_DIRECT unset or truthy):
      ``default.yaml`` already wires ``auto_memory``, ``auto_dream``, ``dream_cron``,
      ``daily_reindex``, ``direct_auto_memory``, ``direct_reextract``, and ``direct_queue``
      to the direct long-term memory steps.

    Rollback (REME_STENO_DIRECT=0/false/off/no):
      Reverts ``auto_memory``, ``auto_dream``, ``dream_cron``, and ``daily_reindex`` back
      to their legacy steps ONLY when still pointing at the built-in direct backends, so
      explicit user overrides are never clobbered.
    """
    if is_steno_direct_enabled(environment):
        return

    jobs = merged.get("jobs")
    if not isinstance(jobs, dict):
        return

    legacy_dream_steps = [
        {
            "backend": "dream_extract_step",
            "file_catalog": "dream",
            "scan_days": 2,
            "max_units": 5,
            "max_chars_per_batch": 40000,
        },
        {"backend": "dream_integrate_step"},
        {"backend": "dream_finish_step", "file_catalog": "dream"},
        {"backend": "auto_tag_step"},
    ]

    if isinstance(jobs.get("auto_memory"), dict) and _step_backends(jobs["auto_memory"]) == ["direct_auto_memory_step"]:
        jobs["auto_memory"] = {
            **jobs["auto_memory"],
            "steps": [{"backend": "auto_memory_step"}, {"backend": "auto_tag_step"}],
        }

    if isinstance(jobs.get("auto_dream"), dict) and _step_backends(jobs["auto_dream"]) == ["direct_dream_step"]:
        jobs["auto_dream"] = {
            **jobs["auto_dream"],
            "steps": [dict(s) for s in legacy_dream_steps],
        }

    if isinstance(jobs.get("dream_cron"), dict) and _step_backends(jobs["dream_cron"]) == ["direct_dream_step"]:
        jobs["dream_cron"] = {
            **jobs["dream_cron"],
            "steps": [dict(s) for s in legacy_dream_steps],
        }

    if isinstance(jobs.get("daily_reindex"), dict) and _step_backends(jobs["daily_reindex"]) == [
        "direct_daily_reindex_step"
    ]:
        jobs["daily_reindex"] = {
            **jobs["daily_reindex"],
            "steps": [{"backend": "daily_reindex_step"}],
        }
