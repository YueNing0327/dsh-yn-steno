"""Typed fail-closed errors and strict credential redaction helpers.

Security invariant:
- Never leak API keys, bearer tokens, X-ReMe-API-Token headers, URL credentials,
  or sensitive query strings into exceptions, logs, reprs, or metadata dicts.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "app_secret",
        "authorization",
        "cookie",
        "password",
        "private_key",
        "proxy_authorization",
        "secret",
        "set_cookie",
        "token",
        "x_api_key",
        "x_goog_api_key",
        "x_reme_api_token",
    }
)
_SECRET_SUFFIXES = (
    "_access_key",
    "_api_key",
    "_apikey",
    "_password",
    "_private_key",
    "_secret",
    "_token",
)

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_BEARER_RE = re.compile(
    r"\b(Bearer|Basic|X-ReMe-API-Token|X-API-Key|x-goog-api-key)\s*[:=]?\s*([A-Za-z0-9._~+/=-]{6,})",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"((?:api[_-]?key|access[_-]?key|secret|token|password|authorization)\s*[:=]\s*['\"]?(?:(?:Bearer|Basic)\s+)?)([^\s'\",;}{&]+)",
    re.IGNORECASE,
)
_SK_PREFIX_RE = re.compile(r"\b(sk|rk|pk|tok|key)-[A-Za-z0-9._-]{8,}\b")


def is_secret_key(key: str, value: Any = None) -> bool:
    """Return True if ``key`` denotes a credential field."""
    name = key.lower().replace("-", "_").strip()
    return (
        name in _SECRET_KEYS
        or name.endswith(_SECRET_SUFFIXES)
        or (name == "credential" and not isinstance(value, (dict, list)))
    )


def redact_url(value: str) -> str:
    """Redact userinfo and sensitive query params inside an HTTP(S) URL."""
    if not isinstance(value, str) or "://" not in value:
        return value
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.netloc:
            return value
        netloc = parsed.netloc
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
            userinfo = f"{parsed.username}:***" if parsed.password is not None else "***"
            netloc = f"{userinfo}@{host}"
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        sensitive_query = any(is_secret_key(k, v) for k, v in pairs)
        if netloc == parsed.netloc and not sensitive_query:
            return value
        query = urlencode([(k, "***" if is_secret_key(k, v) else v) for k, v in pairs])
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
    except ValueError:
        return "***"


def _redact_non_url_text(text: str) -> str:
    cleaned = _BEARER_RE.sub(lambda m: f"{m.group(1)} [REDACTED]", text)
    cleaned = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", cleaned)
    cleaned = _SK_PREFIX_RE.sub("[REDACTED]", cleaned)
    return cleaned


def redact_secrets(text: str) -> str:
    """Scrub known credential patterns from arbitrary diagnostic or exception text."""
    if not isinstance(text, str):
        text = str(text)
    parts: list[str] = []
    last_end = 0
    for match in _URL_RE.finditer(text):
        if match.start() > last_end:
            parts.append(_redact_non_url_text(text[last_end : match.start()]))
        redacted_url = _SK_PREFIX_RE.sub("[REDACTED]", redact_url(match.group(0)))
        parts.append(redacted_url)
        last_end = match.end()
    if last_end < len(text):
        parts.append(_redact_non_url_text(text[last_end:]))
    return "".join(parts)


def redact_structure(value: Any) -> Any:
    """Recursively redact secrets in nested dicts/lists/strings."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if is_secret_key(ks, v):
                out[ks] = "***"
            else:
                out[ks] = redact_structure(v)
        return out
    if isinstance(value, list):
        return [redact_structure(item) for item in value]
    if isinstance(value, tuple):
        return [redact_structure(item) for item in value]
    if isinstance(value, str):
        return redact_secrets(value)
    return value


class ModelAdapterError(RuntimeError):
    """Base error with stable error_code and automatically redacted message/details."""

    default_code = "MODEL_ADAPTER_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(safe_msg)
        self.error_code = error_code or self.default_code
        self.retryable = bool(retryable)
        self.details: dict[str, Any] = redact_structure(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "errorCode": self.error_code,
            "error": str(self),
            "retryable": self.retryable,
            "details": self.details,
        }


class ModelUnavailableError(ModelAdapterError):
    """No configured or reachable model is available (never fake success)."""

    default_code = "MODEL_UNCONFIGURED"


class RemoteModelDisabledError(ModelAdapterError):
    """Configured model targets a remote endpoint while remote calls are disabled."""

    default_code = "REMOTE_MODEL_DISABLED"


class ModelBindingError(ModelAdapterError):
    """Host session/model binding missing, mismatched, stale, or forbidden for history."""

    default_code = "BINDING_MISMATCH"


class ModelCancelledError(ModelAdapterError):
    """Extraction cancelled via host abort, cancel token, or task cancellation."""

    default_code = "MODEL_CANCELLED"


class ModelTimeoutError(ModelAdapterError):
    """Extraction exceeded configured request/model timeout."""

    default_code = "MODEL_TIMEOUT"


class ModelCallError(ModelAdapterError):
    """Underlying model transport/provider call failed."""

    default_code = "MODEL_CALL_FAILED"


class ModelOutputError(ModelAdapterError):
    """Model returned invalid, malformed, or schema-violating five-field output."""

    default_code = "INVALID_MODEL_OUTPUT"
