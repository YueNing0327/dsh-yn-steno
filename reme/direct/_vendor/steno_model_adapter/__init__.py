"""Steno Direct five-field model adapter (ReMe 3.4.1 / DSH host-model compatible)."""

from .errors import (
    ModelAdapterError,
    ModelBindingError,
    ModelCancelledError,
    ModelCallError,
    ModelOutputError,
    ModelTimeoutError,
    ModelUnavailableError,
    RemoteModelDisabledError,
    redact_secrets,
    redact_structure,
    redact_url,
)
from .extractor import (
    CancelToken,
    ExtractionResult,
    FiveFieldModelExtractor,
)
from .integration import (
    HOST_EXCHANGE_CONTEXTVAR_NAME,
    build_auto_memory_extractor,
    build_reextract_extractor,
    create_direct_extractors_for_app,
    inspect_app_model_capability,
)
from .prompt import (
    DEFAULT_FIVE_FIELD_INSTRUCTION,
    FIVE_FIELD_SYSTEM_PROMPT,
    build_correction_messages,
    build_extraction_messages,
    normalize_order,
    parse_five_field_response,
    validate_five_field_actions,
)
from .resolver import (
    ExtractionPurpose,
    HostContinuationScope,
    ModelPolicy,
    ModelResolution,
    ReextractHostGrant,
    resolve_model_binding,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CancelToken",
    "DEFAULT_FIVE_FIELD_INSTRUCTION",
    "ExtractionPurpose",
    "ExtractionResult",
    "FIVE_FIELD_SYSTEM_PROMPT",
    "FiveFieldModelExtractor",
    "HOST_EXCHANGE_CONTEXTVAR_NAME",
    "HostContinuationScope",
    "ModelAdapterError",
    "ModelBindingError",
    "ModelCallError",
    "ModelCancelledError",
    "ModelOutputError",
    "ModelPolicy",
    "ModelResolution",
    "ModelTimeoutError",
    "ModelUnavailableError",
    "ReextractHostGrant",
    "RemoteModelDisabledError",
    "build_auto_memory_extractor",
    "build_correction_messages",
    "build_extraction_messages",
    "build_reextract_extractor",
    "create_direct_extractors_for_app",
    "inspect_app_model_capability",
    "normalize_order",
    "parse_five_field_response",
    "redact_secrets",
    "redact_structure",
    "redact_url",
    "resolve_model_binding",
    "validate_five_field_actions",
]
