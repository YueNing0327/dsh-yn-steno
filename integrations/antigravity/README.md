# Steno for Google Antigravity

[中文说明](./README_ZH.md)

Native Google Antigravity plugin packaging the shared `@steno/client-core` MCP server (seven `steno_*` tools) together with root lifecycle hooks (`hooks.json`) for automatic Steno hot-layer mounting.

## Why hooks are required

Antigravity native plugins strictly discover `hooks.json` at the plugin root (`<plugin_dir>/hooks.json`). Without it, `steno_hot` remains lazy-loaded and new sessions do not automatically receive the published persona, soft rules, and public memory.

This plugin ships:

- **`plugin.json`**: Native Antigravity plugin manifest.
- **`mcp_config.json`**: Stdio MCP bridge exposing the seven `steno_*` tools (`steno_search`, `steno_load`, `steno_write`, `steno_hot_write` eager; `steno_find`, `steno_list`, `steno_hot` on-demand). `steno_hot_write` atomically persists hot-layer updates to disk for subsequent sessions without refreshing the active conversation's injected prompt.
- **`hooks.json` + `hooks/inject.mjs`** (inject-once per conversation):
  - `SessionStart`: Injects the bound workspace's published hot layer once at conversation start via `injectSteps[{ systemMessage: { systemMessage } }]` and records `{ injected: true, binding }`.
  - `PreInvocation`: Fast-paths immediately when `invocationNum !== 0`, acts as a one-time fallback only if `SessionStart` was skipped or transiently unavailable, and stays completely silent (zero network I/O) once injected.

## Build and install

Use Node.js 22.17+ on the host. Build into a **new absolute directory** (for example `~/.gemini/config/plugins/steno` after backing up any previous version):

```sh
node integrations/antigravity/build.mjs /absolute/path/to/plugins/steno \
  --registry /absolute/path/to/steno/registry.json \
  --default-workspace /absolute/path/to/default/workspace
```

Options:

- `--registry <abs-path>`: Pins `STENO_REGISTRY` in `mcp_config.json` (shared automatically by both `server.mjs` and `hooks/inject.mjs` when `STENO_REGISTRY` is not set in the OS environment).
- `--default-workspace <abs-path>`: Optional fallback workspace used only when Antigravity spawns MCP from a non-workspace directory or opens a conversation with no workspace folder. Never overrides a bound workspace and never leaks across unrelated workspaces.
- `--node <path>`: Override the Node executable path written into `mcp_config.json` and `hooks.json` (defaults to `process.execPath`).
- `--legacy`: Enable the temporary `reme_*` replacement namespace (`STENO_ENABLE_LEGACY_REME_ALIAS=1`).

## Security and isolation

- Uses the same operator-owned `registry.json`, token verification, backend health check, and symlink/hardlink checks (`openRegistry` + `steno_hot`) as DSH and Codex.
- Respects `rootAgentsOnly` (skips subagent events when `rootConversationId !== conversationId` or subagent markers are present), `hotEnabled`, `enableHotTool`, and `hotDryRun`.
- Fails closed on unbound workspaces, ambiguous multi-space windows, redirected directories, or mid-conversation binding changes; fails open (returns `{}`) on local/network errors so user turns are never blocked.
- Stores only a minimal per-conversation state file (`injected`, `binding` hash) under `PLUGIN_DATA/steno-hooks/<conversationId>.json`; never writes to untrusted stdin paths.

## Test

```sh
cd integrations/antigravity
npm test
```
