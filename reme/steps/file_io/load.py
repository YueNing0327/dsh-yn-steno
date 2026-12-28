"""Load a complete text file for an interactive editor or agent tool."""

from datetime import datetime

from ._base import _FileIOStep
from ._file_io import read_file_safe
from ._path import check_path_permission, display_path, is_private_workspace_path, resolve_path
from ...core.registry import R
from ...twinwake.steno_v3.l0_auth import check_markdown_memory_gate, load_direct_policy
from ...utils.files.file_version import check_file_version

DEFAULT_EDITOR_MAX_BYTES = 5 * 1024 * 1024

_GATE_ERROR_MESSAGES = {
    "memory_revoked": "memory file is revoked and cannot be read",
    "future_memory": "memory file has a future timestamp and cannot be read yet",
    "memory_restricted": "memory file is restricted and cannot be read",
}


@R.register("load_step")
class LoadStep(_FileIOStep):
    """Return complete text without the truncation used by agent-facing reads.

    By default (`enforce_memory_gate=True`, server-configured via kwargs only—never
    overridable from request context), blocks revoked and future-dated memory files so
    model-facing `steno_load` / `steno_find` cannot bypass search L0 gates. Local
    panel/editor endpoints opt out explicitly via server-side step kwargs.
    """

    async def execute(self):
        assert self.context is not None
        raw_path = str(self.context.get("path") or "")
        max_bytes = int(self.context.get("max_bytes") or self.kwargs.get("max_bytes") or DEFAULT_EDITOR_MAX_BYTES)
        target, error = resolve_path(self.workspace_path, raw_path)
        if error or target is None:
            self._fail(error or "invalid path", path=raw_path)
            return self.context.response
        if not check_path_permission(self.workspace_path, target, self.context.get("_allowed_paths")):
            self._fail("no permission to read this file", path=raw_path)
            return self.context.response
        if not self.kwargs.get("allow_private", False) and is_private_workspace_path(
            self.workspace_path,
            target,
            metadata_dir=str(self.config_value("metadata_dir")),
            mem_session_dir=str(self.config_value("mem_session_dir")),
        ):
            self._fail("no permission to read private internal file", path=raw_path)
            return self.context.response
        if not target.is_file():
            self._fail("file does not exist", path=raw_path)
            return self.context.response

        stat = target.stat()
        if stat.st_size > max_bytes:
            self._fail(
                f"file is too large for the editor ({stat.st_size} bytes; limit {max_bytes})",
                code="file_too_large",
                path=raw_path,
                size=stat.st_size,
                max_bytes=max_bytes,
            )
            return self.context.response
        try:
            content, encoding = await read_file_safe(target, max_bytes=max_bytes, require_complete=True)
            check_file_version(target, stat, target.lstat())
        except Exception as exc:  # pylint: disable=broad-except
            self._fail(f"load failed: {exc}", path=raw_path)
            return self.context.response

        # Server-only step kwarg: never read from self.context so model callers cannot spoof panel exemption.
        if bool(self.kwargs.get("enforce_memory_gate", True)):
            metadata_dir = "metadata"
            try:
                metadata_dir = str(self.config_value("metadata_dir") or "metadata")
            except Exception:
                metadata_dir = "metadata"
            policy = load_direct_policy(self.workspace_path, metadata_dir=metadata_dir)
            rel_posix = display_path(self.workspace_path, target).lower()
            if rel_posix.endswith(".jsonl") and "/dialog/" in rel_posix and policy is not None:
                if target.stem in policy.revoked_sessions:
                    self._fail(_GATE_ERROR_MESSAGES["memory_revoked"], code="memory_revoked", path=raw_path)
                    return self.context.response
            if target.suffix.lower() in {".md", ".markdown"}:
                allowed, code = check_markdown_memory_gate(content, policy=policy)
                if not allowed:
                    err_code = code or "memory_restricted"
                    self._fail(
                        _GATE_ERROR_MESSAGES.get(err_code, _GATE_ERROR_MESSAGES["memory_restricted"]),
                        code=err_code,
                        path=raw_path,
                    )
                    return self.context.response

        self.context.response.success = True
        self.context.response.answer = content
        self.context.response.metadata.update(
            {
                "path": raw_path,
                "exists": True,
                "type": "file",
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "encoding": encoding,
            },
        )
        return self.context.response
