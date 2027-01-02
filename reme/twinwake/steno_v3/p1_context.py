"""Request-local P1 options and L0-admitted evidence, never a process-level history cache."""
from __future__ import annotations

import os
from contextvars import ContextVar
from functools import wraps

_OPTIONS = (
    "INLINE_DATE", "INLINE_DATE_MAX_HITS", "INLINE_DATE_MAX_TOK",
    "UPDATE_BADGE", "UPDATE_BADGE_MAX", "CLOCK_GATE", "CLOCK_MAX_ACTIVE",
)
_request = ContextVar("steno_p1_request", default=None)
_CALENDAR_BIND = "STENO_353_CALENDAR_BIND"


def setting(name: str, default: str = "off") -> str:
    request = _request.get()
    return (request[0] if request is not None else os.environ).get(name, default)


def calendar_bind_enabled() -> bool:
    """Opt in explicitly; snapshot with the other read options for the entire request."""
    return setting(_CALENDAR_BIND) == "1"


def records():
    request = _request.get()
    return request[1] if request is not None else ()


def by_root():
    request = _request.get()
    return request[3] if request is not None else {}


def links():
    request = _request.get()
    return request[2] if request is not None else None


def bind_links(supersedes, heads, statuses):
    request = _request.get()
    if request is not None:
        _request.set((request[0], request[1], (supersedes, heads, statuses), request[3]))


def with_p1_context(method):
    """Freeze switches across ranking, trial packs, refill and live-auth commit."""
    @wraps(method)
    def run(self, view, *args, **kwargs):
        options = {"STENO_351_" + key: os.environ["STENO_351_" + key]
                   for key in _OPTIONS if "STENO_351_" + key in os.environ}
        options[_CALENDAR_BIND] = os.environ.get(_CALENDAR_BIND, "0")
        sources = {}
        if (options.get("STENO_351_UPDATE_BADGE") in ("explicit", "strict_lexical")
                or options.get("STENO_351_INLINE_DATE") == "strict"):
            sources = {r.record_id: r for r in view.records}
        token = _request.set((options, view.records, None, sources))
        try:
            return method(self, view, *args, **kwargs)
        finally:
            _request.reset(token)

    return run
