"""``frontmatter_update_step`` — set frontmatter keys on a markdown file.

Read-modify-write the YAML frontmatter; body content is untouched.

Input shape: ``frontmatter_update_step path=foo.md metadata={"x": "y", "z": "w"}``
— ``metadata`` is an explicit dict whose entries are merged into the
file's frontmatter (existing keys overwritten, missing keys inserted).

``path`` is a path relative to the workspace. Non-markdown targets return
``error="not markdown"``. An empty or missing ``metadata`` returns
``error="no fields to update"``.
"""

import frontmatter

from ._base import _FileIOStep, frontmatter_target
from ._entity_guard import (
    normalize_and_filter_entities,
    normalize_due_object,
    normalize_event_key,
    normalize_facet,
    normalize_origin_turns,
)
from ._file_io import write_file_safe
from ...core.registry import R


@R.register("frontmatter_update_step")
class FrontmatterUpdateStep(_FileIOStep):
    """Set frontmatter keys on a markdown file from a ``metadata`` dict.

    Permission: honors the request-scoped ``_allowed_paths`` constraint
    injected by the server into the RuntimeContext;
    without it, restricting read/edit/write alone would still leave
    frontmatter of arbitrary workspace Markdown files mutable.

    ``_allowed_frontmatter_keys`` optionally limits updates to an injected
    list of top-level keys.  Omitting it (or setting it to ``None``) preserves
    the unrestricted historical behavior.
    """

    async def execute(self):
        assert self.context is not None
        path: str = self.context.get("path") or ""
        assert path, "path is required"
        metadata = self.context.get("metadata") or {}
        assert isinstance(metadata, dict), "metadata must be a dict"

        allowed_keys = self.context.get("_allowed_frontmatter_keys")
        key_error: str | None = None
        if allowed_keys is not None:
            if not isinstance(allowed_keys, list) or any(not isinstance(key, str) for key in allowed_keys):
                key_error = "_allowed_frontmatter_keys must be a list of strings"
            else:
                allowed = set(allowed_keys)
                denied = [key for key in metadata if not isinstance(key, str) or key not in allowed]
                if denied:
                    names = ", ".join(sorted(repr(key) for key in denied))
                    key_error = f"frontmatter key(s) not allowed: {names}"

        allowed_paths = self.context.get("_allowed_paths")
        async with frontmatter_target(self.file_store.workspace_path, path, allowed_paths) as (target, payload):
            if target is not None:
                if not metadata:
                    payload["error"] = "no fields to update"
                elif key_error:
                    payload["error"] = key_error
                else:
                    sanitized_meta = dict(metadata)
                    drop_keys: list[str] = []
                    for ent_key in ("entities", "entity_keys"):
                        if ent_key in sanitized_meta and sanitized_meta[ent_key] is not None:
                            sanitized_meta[ent_key] = normalize_and_filter_entities(
                                sanitized_meta[ent_key],
                                strict_type=False,
                            )
                    if "ev" in sanitized_meta and sanitized_meta["ev"] is not None:
                        cleaned_ev = normalize_event_key(sanitized_meta["ev"], strict_type=False)
                        if cleaned_ev is not None:
                            sanitized_meta["ev"] = cleaned_ev
                        else:
                            sanitized_meta.pop("ev", None)
                            drop_keys.append("ev")
                    if "due" in sanitized_meta and sanitized_meta["due"] is not None:
                        cleaned_due = normalize_due_object(sanitized_meta["due"], strict_type=False)
                        if cleaned_due is not None:
                            sanitized_meta["due"] = cleaned_due
                        else:
                            sanitized_meta.pop("due", None)
                            drop_keys.append("due")
                    if "fc" in sanitized_meta and sanitized_meta["fc"] is not None:
                        cleaned_fc = normalize_facet(sanitized_meta["fc"], strict_type=False)
                        if cleaned_fc is not None:
                            sanitized_meta["fc"] = cleaned_fc
                        else:
                            sanitized_meta.pop("fc", None)
                            drop_keys.append("fc")
                    if "ot" in sanitized_meta and sanitized_meta["ot"] is not None:
                        sanitized_meta["ot"] = normalize_origin_turns(sanitized_meta["ot"], strict_type=False)
                    post = frontmatter.loads(target.read_text(encoding="utf-8"))
                    post.metadata.update(sanitized_meta)
                    for dk in drop_keys:
                        post.metadata.pop(dk, None)
                    await write_file_safe(target, frontmatter.dumps(post))
                    try:
                        await self._index_file_changes([target])
                    except Exception as exc:
                        payload["error"] = str(exc)
                    payload["updated"] = sanitized_meta

        if "error" in payload:
            self.context.response.success = False
            self.context.response.answer = f"Error: {payload['error']}"
            self.logger.info(f"[{self.name}] update failed path={path} error={payload['error']!r}")
        else:
            self.context.response.success = True
            self.context.response.answer = f"Updated {len(metadata)} key(s) on {path}"
            self.logger.info(f"[{self.name}] path={path} keys={list(metadata.keys())}")
        self.context.response.metadata.update(payload)
