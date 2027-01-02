# Steno for Claude Code

[中文说明](./README_ZH.md)

This adapter uses the shared Node stdio bridge, not a transparent proxy to every service job.
In 3.5.4 it exposes up to seven shared Steno tools. It does not open Codex sessions, start a service, process
conversation transcripts, run a scheduler or inject historical instructions.

[Start the Steno 3.5.4 backend](../dsh/README.md) separately. Set `STENO_REGISTRY` to an operator-owned
absolute JSON file following the [workspace example](../codex/README.md#bind-an-existing-service).
Launch the host in the intended workspace. The binding uses its real cwd, never a tool parameter.
A failed or missing binding is an error, not permission to switch libraries.

With Node.js 22.17+ on the host, prepare a new marketplace from the root of the [v3.5.4 checkout](https://github.com/YueNing0327/dsh-yn-steno/tree/v3.5.4):

```sh
node integrations/claude_code/build.mjs /absolute/path/steno-market
```

Install the generated directory (not the checkout) in Claude Code:

```text
/plugin marketplace add /absolute/path/steno-market
/plugin install steno@steno-marketplace
```

Drain pending work and remove any older collector before enabling the new plugin. Rebuild after code changes and reconnect MCP whenever code or registry settings change. Verify the service with a read-only `steno_list` call; discovery alone does not prove the binding works.

Query with `steno_search`, retaining the original core
question plus optional neutral checks. Verify sources with `steno_list`, `steno_find` and
`steno_load`. Read published preferences with `steno_hot`. Use `steno_write` to create a new
summary or link a correction via `metadata.supersedes_ids`, never to overwrite an existing note.

With both hot and write tools enabled in a writable space, use `steno_hot_write` to save a standing preference.
Read it back directly with `steno_hot`. Both require a valid local binding and token, but not a live HTTP service.
Publisher-managed shared pools only accept new or updated additional rules under their configured policy.
**This adapter has no automatic hot-layer hook**: it does not inject the new value into this or future conversations.

`STENO_ENABLE_LEGACY_REME_ALIAS=1` temporarily replaces the prefix; it never doubles the tools.

The stdio tests run with `npm test` in `integrations/codex` and cover both packaged adapters.
This is isolated protocol validation, not a Claude Code host test. The old Python integration
remains for compatibility tests and is excluded from the Steno build.
