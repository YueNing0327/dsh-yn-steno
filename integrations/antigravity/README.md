# Steno for Google Antigravity

[中文说明](./README_ZH.md)

Native Google Antigravity plugin packaging the shared `@steno/client-core` MCP server (up to seven `steno_*` tools) together with root lifecycle hooks (`hooks.json`) for automatic Steno hot-layer mounting.

## Why hooks are required

Antigravity native plugins strictly discover `hooks.json` at the plugin root (`<plugin_dir>/hooks.json`). Without it, `steno_hot` remains lazy-loaded and new sessions do not automatically receive the published persona, soft rules, and public memory.

This plugin ships:

- **`plugin.json`**: Native Antigravity plugin manifest.
- **`mcp_config.json`**: Stdio MCP bridge exposing the seven `steno_*` tools (`steno_search`, `steno_load`, `steno_write`, `steno_hot_write` eager; `steno_find`, `steno_list`, `steno_hot` on-demand). `steno_hot_write` atomically persists hot-layer updates to disk for subsequent sessions without refreshing the active conversation's injected prompt.
- **`hooks.json` + `hooks/inject.mjs`** (inject-once per conversation):
  - `SessionStart`: Injects the bound workspace's published hot layer once at conversation start via `injectSteps[{ systemMessage: { systemMessage } }]` and records `{ injected: true, binding }`.
  - `PreInvocation`: Fast-paths immediately when `invocationNum !== 0`, acts as a one-time fallback only if `SessionStart` was skipped or transiently unavailable, and stays completely silent (zero network I/O) once injected.

## Build and install

[Start a Steno 3.5.4 backend](../dsh/README.md) and prepare an external registry using the [workspace example](../codex/README.md#bind-an-existing-service). The plugin does not start the backend or automatically upload conversations.

Use Node.js 22.17+ from the root of the [v3.5.4 checkout](https://github.com/YueNing0327/dsh-yn-steno/tree/v3.5.4). Build into a **new absolute directory** (for example `~/.gemini/config/plugins/steno` after backing up any previous version):

```sh
node integrations/antigravity/build.mjs /absolute/path/to/plugins/steno \
  --registry /absolute/path/to/steno/registry.json
```

Do not move the build: the MCP command contains an absolute path. Reload the plugin and reconnect MCP. Verify the service with `steno_list` and the local hot layer with `steno_hot`. The latter does not prove service health. With multiple spaces, check that the tools and hooks select the same library before writing.

Options:

- `--registry <abs-path>`: Pins `STENO_REGISTRY` in `mcp_config.json` (shared automatically by both `server.mjs` and `hooks/inject.mjs` when `STENO_REGISTRY` is not set in the OS environment).
- `--default-workspace <abs-path>`: Prefer omitting this for multi-space setups. The MCP server tries this fallback if its process cwd is unbound. The hook tries it only with no workspace paths and a missing or home-directory cwd. Both prefer a matched directory.
- `--node <path>`: Override the Node executable path written into `mcp_config.json` and `hooks.json` (defaults to `process.execPath`).
- `--legacy`: Enable the temporary `reme_*` replacement namespace (`STENO_ENABLE_LEGACY_REME_ALIAS=1`).

## Security and isolation

- `steno_write` creates notes; `steno_hot_write` updates standing preferences in the bound space. Hot-layer reads and writes work offline, subject to registry, token and directory checks. Read-only spaces and `hotDryRun` block hot writes. Publisher-managed pools only allow adding or updating additional rules under their publishing policy.
- Respects `rootAgentsOnly` (skips subagent events when `rootConversationId !== conversationId` or subagent markers are present), `hotEnabled`, `enableHotTool`, and `hotDryRun`.
- If the hook cannot bind, cannot disambiguate multiple matched spaces using cwd, detects a changed binding or fails to read the hot layer, it skips injection and returns `{}` without blocking the turn.
- Each `steno-hooks/<conversationId>.json` records only `injected` and the binding hash. Its parent is chosen in order from `STENO_ANTIGRAVITY_STATE_DIR`, `PLUGIN_DATA`, or `~/.gemini/antigravity/plugin_data/steno`.

## Test

```sh
cd integrations/antigravity
npm test
```
