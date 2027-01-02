# Steno v3 Plugin for DeepSeek Harness (`@yuening0327/dsh-steno-plugin`)

[中文说明](./README_ZH.md)

> **3.5.4 is the current release.** See the [direct-write contract](../../reme/direct/README.md). Browsing does not rebind sessions. The Status tab previews rebuilds before confirmation. Only the owner can explicitly target other managed spaces. Batch rebuilds and snapshot restores run per space, not as one transaction.

**Steno** (`@yuening0327/dsh-steno-plugin` v3.5.4) is an independent, local-first long-term memory suite for **DeepSeek Harness (DSH)**, developed in [YueNing0327/dsh-yn-steno](https://github.com/YueNing0327/dsh-yn-steno) on top of [AgentScope ReMe](https://github.com/agentscope-ai/ReMe).

Start with [Install and add spaces](#2-install-and-add-spaces). Use the release `.tgz` containing the Python wheel, not the auto-generated GitHub source archive. By default you get:

- **7 unified `steno_*` agent tools**: `steno_search`, `steno_find`, `steno_list`, `steno_load`, `steno_write` (atomic create-only), `steno_hot`, and `steno_hot_write`.
- **Hot-layer system prompt attachment** (`order: 10300`, `interpolate: false`, `WeakMap` session snapshot, no fallback on failure).
- **Multi-space memory browser** (read-only browsing via `remePanel/*`; rebuilds and rollbacks in Status are separate management operations).
- **Managed startup** prepares the runtime, ports and model automatically. A fresh install does not require the legacy manual bootstrap scripts.

### 3.5.4 retrieval, writes and upgrades

The managed backend defaults to `STENO_35_GA_ENABLED=1`. The plugin includes the D2_H2 reranker weights; the 0.6B embedding model is a separate download. Retrieval can fall back to R4 if required vectors or dependencies are unavailable. Automatic memory uses direct five-field writes instead of the legacy write and distillation pipeline. Back up existing libraries before upgrading and check externally managed backends separately.

The managed backend sets `STENO_354_ENABLED=1`. **This does not guarantee GPU use on every query.** Depending on the query and available resources, the engine can use retrieval alone or V18.1 reranking. The latter scores up to 120 candidates and can add up to six matching sentences within the overall budget. See the installation checks below.

### 3.3.0 Balanced refill

With `STENO_BALANCED_REFILL=1` (default), Steno keeps the evidence already delivered, then uses spare room and savings from removing duplicate timestamps in assistant headers to restore sentences or add authorized evidence. Each change is charged against the entire packet. Revocations take precedence. L3 accepts explicit `pruner` and `observer` callbacks.

Set `STENO_BALANCED_REFILL=0` **in the reader process** to disable balanced refill only. This does not reverse other changes in later releases. Changing another shell's environment does not update a running backend. Upgrade external backends separately and verify the `reme-ai 0.4.3` build by its release SHA-256.

### 3.2.1 fixes

Preserve distinct fragments on the same line, order corrections across time zones, suppress cancelled reminders, label Codex persona constraints and isolate invalid DSH queue batches.

### 3.2.0 client changes

- DSH and the stdio adapters share one Node ESM client core. Use the user's original question, plus one or two neutral checks only when a prior fact could change the answer. To verify sources, list paths, find literal lines and load the underlying note.
- Write with either `title` + `summary` or `path` + `name` + `description` + `content`. Create corrections at a **new path** with `metadata.supersedes_ids`. The client checks credentials, real paths, file leases, a SHA-256 content receipt and a matching local + HTTP read-back. A write requires the actual local storage tree with `control/` and `memory/`; remote-only connections must not assume writes work.
- `npm pack` stages the runtime modules from the sibling core; use the normal npm lifecycle (do not suppress scripts). `npm run pack:check` extracts the archive, compares bytes and imports it outside the source tree. As before, stage the matching managed Python wheel in `vendor/wheels/` first.

### 3.2.0 backend warmup

By default, Steno v3 prepares local indexes in the background after the HTTP listener starts and batches BM25 statistics. It does not call a model to generate answers. Health checks can succeed before warmup completes, so early queries may still wait. Set `STENO_STARTUP_WARMUP=0` and restart the backend to build on demand. Upgrade external backends separately; replacing this plugin does not refresh an existing Python environment.

### 3.1.1 backend

- On the primary `steno_search` query, Steno prioritizes up to three visible, dated records that are due or conflict with a date in the question. These are candidates, not guaranteed answers. No background alarm or notification is created. Set `STENO_DUE_INDEX_ENABLED=0` in the backend environment and restart to restore the previous search behavior. Dated daily notes such as `daily/YYYY-MM-DD.md` use the local calendar day; future daily files are excluded. Undated notes remain searchable without inventing a due date.
- Warm searches reuse indexes and tokenization work. Packing checks rendered token costs while retaining the 4,500-token hard limit and revocation checks.


---

## 1. Attribution, License & Differences vs Upstream ReMe

### Upstream Attribution & Hybrid License
- **Upstream Base**: Built on [agentscope-ai/ReMe](https://github.com/agentscope-ai/ReMe) (Copyright 2025 Alibaba Group), whose original code and derivative modifications remain under [Apache License 2.0](../../LICENSE-APACHE).
- **Steno Original Modules**: Independently developed Steno v3 retrieval/packing modules, D12P reader & inference weights, `dsh-steno-plugin`, and `dsh-memory-panel` (Copyright 2026 YueNing0327) are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](../../LICENSE-MITNC). See [LICENSE](../../LICENSE) and [THIRD_PARTY.md](../../THIRD_PARTY.md) for the exact scope and third-party notices (TwinWake MIT, Ornn MIT, lunar-python/tiktoken MIT).

### Key Differences vs Upstream `@agentscope-ai/reme-dsh-plugin`

| Dimension | Upstream `@agentscope-ai/reme-dsh-plugin` | Steno v3 (`@yuening0327/dsh-steno-plugin`) |
| --- | --- | --- |
| **Package & Repository** | `@agentscope-ai/reme-dsh-plugin` (`agentscope-ai/ReMe`) | `@yuening0327/dsh-steno-plugin` (`YueNing0327/dsh-yn-steno`) |
| **Agent Tools** | Single `reme_search` tool | 7 separated `steno_*` tools (`steno_search`, `steno_find`, `steno_list`, `steno_load`, `steno_write`, `steno_hot`, `steno_hot_write`); opt-in prefix replacement |
| **Retrieval & Budget** | Standard ReMe single-query search | Steno v3 four-cut architecture, true `asyncio.gather` multi-query concurrency (`query` + `queries[]`), source provenance + deduplication, strict 4,500-token evidence packing |
| **Write Safety** | Backend `/save` / `/write` | Model tool `steno_write` is strictly OS-atomic create-only (`O_CREAT\|O_EXCL` via `/write_create_only`, 0 `/save` calls in model plugin) with correction-chain metadata (`supersedes_ids`, `event_type`, `date_clue_text`) |
| **Hot Layer** | None (session guidance only) | Built-in hot-layer injector (`rules.json`, `persona.json`, `public.json`) + `steno_hot` inspection and `steno_hot_write` persistence |
| **Sidebar Panel** | Status & Settings page | Merged read-only multi-space sidebar browser (notes, backlinks, hot layer, diagnostics) with strict `READ_JOBS` whitelist |
| **Build & Install** | Requires TypeScript + esbuild build step | Pure ESM host (`index.mjs`) + zero-bundler browser module (`client.js`); use the wheel-bearing `.tgz` for managed installation |
| **Retrieval switch** | N/A | `STENO_354_ENABLED=0` disables the 3.5.4 read path without restoring old software or data |

---

## 2. Install and add spaces

Install a multi-space plugin tarball including the Python wheel into DSH. Earlier single-library builds do not include this feature. The plugin provisions one `default` space. No port, router script or manual bootstrap is required. First use needs Python 3.11+ with venv and pip and access to dependency and weight sources or suitable local caches.

For a fresh install, download the [release tarball](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/yuening0327-dsh-steno-plugin-3.5.4.tgz), verify it against [SHA256SUMS.txt](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/SHA256SUMS.txt) and run the command below from the download directory. On Windows run `Get-FileHash ./yuening0327-dsh-steno-plugin-3.5.4.tgz -Algorithm SHA256`; on Linux use `sha256sum ./yuening0327-dsh-steno-plugin-3.5.4.tgz`. Compare the line for that exact filename and stop on a mismatch. Before upgrading existing libraries, back them up and review [migration and rollback](docs/spaces-migration.md).

```sh
dsh plugin --profile desktop add ./yuening0327-dsh-steno-plugin-3.5.4.tgz
```

Open an existing workspace in DSH, then open the Steno component under Plugins. Turn on independent memory for that workspace; use its path to tell identical names apart. Rename workspaces in DSH. Automatic memory is a separate switch per library; dream status is read-only. The Steno sidebar panel shows the session's library separately from the one you are browsing.

Only a live session registered in the host can use the tools. The workspace switch takes effect for new sessions. Existing sessions stay pinned to their original library; disabling a workspace pauses its queue without moving or deleting data. A registered child workspace has its own switch; unregistered subdirectories use the longest matching root. Invalid rows do not disable healthy libraries or trigger failover.

### Check what is running after an upgrade

Managed bootstrap checks a signature derived from the wheel and model settings, not just a package version. Upgrade the server separately if you use `STENO_PYTHON`, a manually provisioned environment or an external service. Keep the same `workspaceDir` and space mappings; changing the runtime root can point you at an empty library.

1. Check the installed `package.json` name and version. Verify that DSH loads only one Steno instance. If a hot reload still resolves the old directory, check for duplicate configuration and the backend interpreter path before restarting the host when idle. Never start a second writer against the same library.
2. Check each space in Status: health, endpoint, directory and session ownership. **Healthy does not mean warmed up.** In a new session, look up a known note twice and compare the first and second latency.
3. To identify the actual retrieval path, inspect `metadata.runtime_trace` on the local backend's `/search` response, not just the text returned to the model. Check `commit_ok`, `embedding_active` and `final_tokens`. Keep the raw response private.

| Observation | Meaning |
| --- | --- |
| `r4_model_version = 3.5.4:d2_h2:v18.1` | V18.1 ran. The internal `steno_354.complete_mode` label `v17_single_view_unified` names the path, not the weight version. |
| `r4_model_version = 3.5.4:d2_h2:cpu_w2` | 3.5.4 retrieval without the GPU reranker, not necessarily BM25 alone. This can be intentional scene selection; check `steno_354.fallback_reason` for a fallback. |
| Neither | Check feature flags, vectors, `steno_354.reason` if present, and the installed wheel. The version string `reme-ai 0.4.3` alone cannot distinguish builds. |

Common fallback reasons: `missing_v18_1_assets` indicates an invalid path or missing files; `no_bf16_cuda` indicates that the active interpreter lacks the required GPU support; `v18_1_checksum_mismatch` means that the backbone or pruning head failed verification. Check the model source and installation path rather than disabling verification.

## 3. Configuration

Use `{}` for defaults or set `spaces` to an array of objects. Each has a stable `id`, display `name`, `workspaceDirs`, `autoMemoryEnabled` (true, every `autoMemoryInterval` completed turns, default 4 unless explicitly configured), `autoDreamEnabled` (false), `dreamCron` and `sharedReadSpaces` (empty). A read grant is directional and requires an explicit `readSpace` tool argument. It cannot redirect writes, hot memory, background jobs or failed requests. To share hot layers, point all participants at the same external `hotDir` and opt each into `sharedHotDir`.

Delivery and extraction have separate controls. The managed backend defaults to `STENO_LIVE_BATCH_SIZE=4`, the maximum consecutive turns to combine during automatic extraction, not a delivery interval.

A legacy top-level endpoint remains an external default. For existing servers use `managed:false` and set `dataDir`, loopback `endpoint`, `tokenFile` and `hotDir`. An external-only list does not implicitly add a default. See [example settings and storage layout](docs/spaces.md), [five external spaces](docs/spaces-migration.example.json) and [offline migration and rollback](docs/spaces-migration.md).

| Config Key | Env Variable | Default | Description |
| --- | --- | --- | --- |
| `endpoint` | `STENO_ENDPOINT` | `automatic` | Steno HTTP backend URL (no embedded credentials, query, or fragment). |
| `authToken` | `STENO_API_TOKEN` | `""` | Optional legacy bearer token sent via `Authorization`. |
| `tokenFile` | `STENO_TOKEN_FILE` | `""` | Optional absolute path to a file containing the API token. |
| `tokenHeader` | `STENO_TOKEN_HEADER` | `X-ReMe-API-Token` | HTTP header carrying the instance token. |
| `language` | `STENO_LANGUAGE` | `zh` | Host language; tool guidance is always bilingual. |
| `searchLimit` | `STENO_SEARCH_LIMIT` | `18` | Default result limit for `steno_search` (1–50). |
| `maxQueries` | `STENO_MAX_QUERIES` | `3` | Total queries, including the primary question (1–3). |
| `hotEnabled` | `STENO_HOT_ENABLED` | `true` | Enable hot-layer system prompt attachment (`order: 10300`). |
| `hotDir` | `STENO_HOT_DIR` | auto-discovered | Directory holding `rules.json`, `persona.json`, `public.json`. |
| `enableWriteTools` | `STENO_ENABLE_WRITE_TOOLS` | `true` | Disabling hides both `steno_write` and `steno_hot_write`. |
| `enableHotTool` | `STENO_ENABLE_HOT_TOOL` | `true` | Disabling hides both `steno_hot` and `steno_hot_write`. |
| `enableMemoryPanel` | `STENO_ENABLE_MEMORY_PANEL` | `true` | Mount the merged read-only multi-space sidebar RPC gateway (`remePanel/*`). |
| `enableLegacyRemeAlias` | `STENO_ENABLE_LEGACY_REME_ALIAS` | `false` | Switch all seven names to the old prefix, never both. |
| `rootAgentsOnly` | `STENO_ROOT_AGENTS_ONLY` | `true` | Skip tool execution for subagent sessions when `true`. |

---

## 4. The 7 `steno_*` Tools Reference

| Tool | Role | Access | Backend Endpoint | Notes |
| --- | --- | --- | --- | --- |
| `steno_search` | Semantic long-term memory recall | Read-only | `/search` | Accepts `query` (preserved as `q_0`) + optional `queries[]` for concurrent multi-angle recall; returns a single deduplicated memory pack capped at **4,500 tokens**. |
| `steno_find` | Literal keyword search in notes/summaries | Read-only | `/list` + `/load` | Exact substring matching returning `[path:Lline]` snippets; **never** calls `/search` or semantic packing. |
| `steno_list` | List memory files in workspace | Read-only | `/list` | Supports relative path prefix and `limit` (1–500) with explicit truncation notice. |
| `steno_load` | Read full content of a memory file | Read-only | `/load` | Path-traversal guarded; bounded by host `loadMaxChars` (up to 524,288). |
| `steno_write` | Create a new `.md` note. Only `daily/` and `digest/` are indexed by default; check `indexed` in the receipt. | Create-only | `/write_create_only` | Enforces OS-atomic `O_CREAT\|O_EXCL` on server (`409` on conflict, never overwrites); supports both write forms above; supports correction-chain metadata (`supersedes_ids`, `event_type`, `date_clue_text`, `status`). |
| `steno_hot` | Read published hot-layer files | Read-only | Local disk (`hotDir`) | Reads published `persona`, `rules`, and `public` hot-layer entries without modifying disk. Filter with optional `query`. |
| `steno_hot_write` | Update the hot layer | Write | Local disk | Requires both hot and write tools. The current session keeps its snapshot. |

**Note or hot layer?** Use `steno_write` for a project decision and `steno_hot_write` for a standing rule. Hot writes default to `upsert`; `remove` and `rollback` are also supported. Verify by ID with `steno_hot`. An already injected snapshot stays unchanged until a new session. Writes fail if the hot layer is disabled, the space is read-only or `hotDryRun` is enabled. Publisher-managed shared pools only support `rules/upsert` on `additionalRules`.

After every 12 verified note creations in the same session, DSH checks for possible duplicates locally at turn end. Matches produce a review-only `control/steno-review-*.json` file in that space. No note is automatically merged or deleted.

> **Legacy Compatibility**: Set `enableLegacyRemeAlias: true` (or `STENO_ENABLE_LEGACY_REME_ALIAS=1`) if existing prompts/workflows still call `reme_search`. The switch applies to all seven tools. Remove any conflicting registrations first. Explicit configuration overrides environment defaults.

---

## 5. Hardware & 0.6B v2 Embedding Model Requirements

- **OS**: Windows 10/11 (x64, PowerShell 5.1+), Linux (x64/arm64), or macOS (Apple Silicon / Intel).
- **Runtime**: Node.js `>= 20.0.0` (tested on Node 22 and 24), Python `>= 3.11` (3.11–3.14).
- **Embeddings**: `YueNing0327/steno-qwen3-embedding-0.6b-v2-mrl` (~1.2 GB) by default. Managed mode uses `STENO_MODEL_CACHE_DIR`, defaulting to `~/.cache/steno/models`. A failed dependency installation or model verification can prevent startup. Check `steno-bootstrap.log` under the runtime root rather than assuming a BM25 fallback.
- **Optional GPU reranker**: the sentence-pruning heads are included, not the complete fine-tuned V18.1 backbone. Neither the embedding model nor the original untuned model can replace it. Put the complete model directory (config, tokenizer and weights) in `~/.steno/models/qwen3-reranker-0.6b-v18.1` or set `STENO_354_BACKBONE_DIR` to its absolute path. The runtime expects SHA-256 `6307d6d4f05ff1abcb77daf262ca8be48aae4d70bed9b229251a2152aa75e558` for `model.safetensors`. [Download V18.1 fine-tuned weights](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip) (~1.2 GB; [SHA-256](https://github.com/YueNing0327/dsh-yn-steno/releases/download/v3.5.4/qwen3-reranker-0.6b-v18.1.zip.sha256)). Restart the backend after extraction.
- **Use restriction**: We fine-tuned V18.1 on data that included MS MARCO. Because [Microsoft’s terms](https://github.com/microsoft/msmarco/blob/master/README.md#terms-and-conditions) limit use of that dataset to non-commercial research, we distribute these fine-tuned weights for non-commercial research only. This is our distribution policy, not a requirement of the [Qwen base model’s Apache 2.0 license](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
- **Check GPU support**: without `PIP_INDEX_URL`, managed bootstrap defaults to the CPU wheel index for PyTorch. Run the command below using the actual backend interpreter. Both values must be `True` for V18.1. A GPU driver or a CUDA build installed only in system Python is insufficient.
- **Offline or existing environment**: prepare the matching release wheel, dependencies and local embedding model in a separate environment. Set `STENO_PYTHON` to the interpreter's absolute path. This skips managed bootstrap; you are responsible for future wheel upgrades. Sharing an embedding service does not share rerankers or authorize cross-space reads.

```sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

---

## 6. Privacy, storage and rollback

Each managed space has its own `~/.steno/spaces/<id>/` with `memory/` (Markdown and indexes), `hot/`, `queue/` and `control/instance-token`. The runtime and local embedding weights are shared; DSH owns explicit configuration. The plugin keeps workspace preferences, per-session pins and port assignments under `~/.steno/control/`. Read-only sidebar RPCs never initiate writes or scheduled jobs.

Automatic summaries and dreams need a configured conversation model (for example a local compatible `LLM_BASE_URL`, `LLM_MODEL_NAME` and, when required, `LLM_API_KEY`). Sending automatic extraction inputs to a remote model also requires explicit server authorization (`REME_STENO_DIRECT_ALLOW_REMOTE_MODEL=1`); a URL and credentials are not consent. Without an explicit model, managed automatic memory can use DSH's DeepSeek Account adapter only when the original live session, deployment, account and model can be verified. It does not authorize dreams or other providers. Otherwise manual tools still operate, automatic memory stays in the local queue or quarantine and dreams stay paused. Disable automatic memory to avoid queuing conversation text. Remote inference providers receive the inputs sent to them.

To disable only GPU reranking, set `STENO_354_V17_SENT_PRUNER=0`. To disable the 3.5.4 read path, set `STENO_354_ENABLED=0`. Restart the actual backend with the chosen environment. Neither is a software downgrade.

Save original settings and a separate snapshot before migration. Drain the old writer before switching, and never run two servers over one library. Unloading stops only managed children and retains user data. Rollback restores the original configuration, not a destructive replacement of new notes.
