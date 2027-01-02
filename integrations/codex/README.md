# Steno for Codex

[中文说明](./README_ZH.md)

Use Steno from a trusted workspace with an already running local service. The Codex client does not
start a backend, run a consolidation timer or upload conversation turns in a Stop hook. Disable the
old plugin and drain its queue before switching. Never enable two collectors for the same history.

<a id="install-the-candidate"></a>

## Install 3.5.4

Use Node.js 22.17+ on the host. From the root of the [v3.5.4 checkout](https://github.com/YueNing0327/dsh-yn-steno/tree/v3.5.4), build into a **new absolute directory** under
a trusted parent. The command copies the shared core, manifest and hooks and resolves the server
entry point. Install that build, **not the checkout or an individual source folder**. Keep the build
at that path: Codex copies hooks and skills to its cache but the packaged MCP command points at
the build. Rebuild to a fresh directory and reinstall after an update.

```sh
node integrations/codex/build.mjs /absolute/path/steno-market
codex plugin marketplace add /absolute/path/steno-market
codex plugin add steno@steno-codex
```

Open the project and review both hooks before trusting them. SessionStart injects the published
hot pool once on verified main conversations at start/resume/compact/clear; UserPromptSubmit only
acts as a one-time fallback if SessionStart was missed and never re-injects on later prompts. The
only state is a binding fingerprint and injected marker (plus optional fallback turn ID).
No prompt or transcript path from hook input selects a library.

## Bind an existing service

For 3.5.4 retrieval, [start the matching backend](../dsh/README.md) separately. Installing the Codex client does not upgrade the service. Use the host-owned
`$CODEX_HOME/steno/registry.json` (default `~/.codex/steno/registry.json`) or set `STENO_REGISTRY`
to one absolute file **for both MCP and hooks**. Do not put credentials in it. Example:

```json
{
  "spaces": [{
    "id": "research",
    "workspaceDirs": ["/absolute/projects/research"],
    "managed": false,
    "endpoint": "http://127.0.0.1:17501",
    "dataDir": "/absolute/data/research",
    "tokenFile": "/absolute/data/research/control/instance-token",
    "hotDir": "/absolute/data/research/hot"
  }]
}
```

Use the actual backend root containing `memory/` and `control/`. Each library needs distinct
credentials. The longest matching workspace root wins. No matching root, invalid configuration,
a failed bound backend or a changed credential never selects another service. Reconnect after
registry edits. `sharedReadSpaces` grants access only to named libraries for the four note reads;
omit it by default. Do not set an MCP cwd to the plugin directory. Treat the registry, credentials,
publisher and their directories as operator-owned and outside model write access.

## Verify and use

The client exposes up to **13 tools**: seven shared tools plus `steno_status`, `steno_set_rule`, `steno_preview`, `steno_save`, and two `codex_*` tools. Space settings can disable hot-layer or write tools. After upgrading, reconnect MCP and check `serverInfo.version` in the `initialize` response. It identifies the client only. Tool discovery does not prove the workspace is bound.

- `steno_status` should report the intended scope and healthy service. `steno_search` preserves
  the original question in `query`; optional `queries` holds one or two neutral checks, not a
  replacement question. Use `steno_list`, `steno_find` and `steno_load` to verify the source.
  Published preferences are separate via `steno_hot`; search text is not padded with them.
- `steno_write` accepts `title` + `summary` or `path` + `name` + `description` + `content`.
  Corrections use a new note with `metadata.supersedes_ids`. Verified creation does not prove recall.
- Use `steno_hot_write` for standing preferences, not regular notes. For example, if the user asks to remember a date format,
  first check `steno_hot`, then submit `{"section":"rules","scene":"Displaying dates","constraint":"Use YYYY-MM-DD"}`.
  Supply the existing ID when updating a rule. An explicit `steno_hot` read sees the disk change immediately;
  it does not rewrite injected context. The next eligible `SessionStart` reads the new version.
  Neither tool needs a live HTTP service, but the local binding, token and hot directory must still be valid.
  Standalone pools allow updates, removal and rollback. Publisher-managed shared pools only allow
  `rules/upsert` on `additionalRules` under a configured publishing policy.
- `codex_sessions` and `codex_transcript` read only matching local main threads. `steno_preview`
  is local and checks inclusive lines, completed exchanges, credentials and a single Shanghai day.
  `steno_save` is disabled unless `codex.spaces.research.allowExternalSave` is true for this space.
  Require explicit user approval for the selected text, destination and external DeepSeek processing.
  Keep host approval prompts enabled. On the same connection pass the same range and digest plus
  `authorize_external: true`. Neither a digest nor a model-supplied flag is proof of consent.
  The client claims each message before submission. Inspect pending receipts in `control/` rather
  than resending after a lost acknowledgement. Confirm the actual model routing on the service.
- `steno_set_rule` needs a separately trusted `codex.spaces.research.hotPublisher` object with
  `originalDir`, `baseline` (SHA-256 of original persona, then rules), `mapFile`, `budgetModule`
  (trusted local ESM exporting `packPools`) and `budgetSHA256`. For this layout point `hotDir` at
  `content/pools`. The publisher checks the original catalog, `content/public.json`, live hashes,
  source links, budget and staged readback. Only additional rules can be updated with `id` and
  `previous`. Publishing changes all approved readers of that pool; never publish private notes.
- For a short migration window only, `STENO_ENABLE_LEGACY_REME_ALIAS=1` switches the advertised
  prefix instead of adding synonyms. Reconnect after changing it. The two host tool names stay fixed.

Run `npm test` in `integrations/codex`. The previous Python integration is retained for compatibility
tests; its installer, screenshots and automatic capture behavior do not apply to Steno.
