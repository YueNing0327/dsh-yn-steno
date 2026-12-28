"""ReMe 3.4.1 built-in direct long-term memory write-side integration."""

from .config import (
    ENV_STENO_DIRECT,
    ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL,
    apply_steno_direct_config,
    is_remote_model_env_allowed,
    is_steno_direct_enabled,
)
from .lifecycle import (
    META_REEXTRACT_LIFECYCLE_HOOK_KEY,
    ReextractLifecycleContext,
    ReextractLifecycleHook,
    ReextractLifecycleResult,
    resolve_reextract_lifecycle_hook,
)
from .model_bridge import (
    META_CHAT_MODEL_KEY,
    META_HOST_SCOPE_KEY,
    META_MODEL_POLICY_KEY,
    META_REEXTRACT_GRANT_KEY,
    META_SPACE_ID_KEY,
    create_auto_memory_extractor,
    create_reextract_extractor,
    inspect_direct_model_capability,
    is_server_remote_model_authorized,
    resolve_model_policy,
    resolve_reextract_model,
)
from .reextract import RemeDirectReextractService
from .steps import (
    DirectAutoMemoryStep,
    DirectDailyReindexStep,
    DirectDreamStep,
    DirectQueueStep,
    DirectReextractStep,
)
from .store import (
    LockedDirectWorkQueue,
    RemeDirectIngestEngine,
    RemeDirectMemoryStore,
    normalize_incoming_messages,
    render_reme_direct_summary_markdown,
    workspace_mutation_lock,
)
from ._vendor.steno_direct.queue import DirectWorkQueue
from ._vendor.steno_model_adapter import (
    CancelToken,
    ExtractionPurpose,
    FiveFieldModelExtractor,
    HostContinuationScope,
    ModelAdapterError,
    ModelPolicy,
    ReextractHostGrant,
)

__all__ = [
    "CancelToken",
    "DirectAutoMemoryStep",
    "DirectDailyReindexStep",
    "DirectDreamStep",
    "DirectQueueStep",
    "DirectReextractStep",
    "DirectWorkQueue",
    "ENV_STENO_DIRECT",
    "ENV_STENO_DIRECT_ALLOW_REMOTE_MODEL",
    "ExtractionPurpose",
    "FiveFieldModelExtractor",
    "HostContinuationScope",
    "LockedDirectWorkQueue",
    "META_CHAT_MODEL_KEY",
    "META_HOST_SCOPE_KEY",
    "META_MODEL_POLICY_KEY",
    "META_REEXTRACT_GRANT_KEY",
    "META_REEXTRACT_LIFECYCLE_HOOK_KEY",
    "META_SPACE_ID_KEY",
    "ModelAdapterError",
    "ModelPolicy",
    "ReextractHostGrant",
    "ReextractLifecycleContext",
    "ReextractLifecycleHook",
    "ReextractLifecycleResult",
    "RemeDirectIngestEngine",
    "RemeDirectMemoryStore",
    "RemeDirectReextractService",
    "apply_steno_direct_config",
    "create_auto_memory_extractor",
    "create_reextract_extractor",
    "inspect_direct_model_capability",
    "is_remote_model_env_allowed",
    "is_server_remote_model_authorized",
    "is_steno_direct_enabled",
    "normalize_incoming_messages",
    "render_reme_direct_summary_markdown",
    "resolve_model_policy",
    "resolve_reextract_lifecycle_hook",
    "resolve_reextract_model",
    "workspace_mutation_lock",
]
