import { createHash, randomUUID } from 'node:crypto';
import { homedir } from 'node:os';
import { join, resolve, sep } from 'node:path';
import { createAutoMemory } from './auto-memory.mjs';
import {
  isSharedEmbeddingExplicit, shouldManageSharedEmbedding, startBackend, startSharedEmbedding,
} from './backend.mjs';
import core from './core.mjs';
import { StenoClient } from './client.mjs';
import { resolveConfig, unwrapVolatile } from './config.mjs';
import { createHotLayerController } from './hot-layer.mjs';
import { matchSession, planSpaces, previewSpaces, verifyHotDirectory, workspaceKey } from './space-plan.mjs';
import { discoverWorkspaces } from './workspace-host.mjs';
import {
  applyPreferences, composeSpaces, directoryKey, loadPreferences, preferenceFor, savePreferences, SessionBindings,
} from './workspace-state.mjs';
import { failure, publicStatus, validateSelection, workspaceCatalog } from './workspace-view.mjs';

function sameBackend(a, b) {
  return ['managed', 'legacy', 'endpoint', 'dataDir', 'tokenFile', 'tokenDigest', 'autoDreamEnabled', 'dreamCron']
    .every(key => a[key] === b[key]);
}

function collectRawSpaceRows(raw) {
  const map = new Map();
  if (!Array.isArray(raw?.spaces)) return map;
  for (const row of raw.spaces) {
    if (!row || typeof row !== 'object' || Array.isArray(row) || typeof row.id !== 'string') continue;
    const key = row.id.toLowerCase();
    const existing = map.get(key);
    if (!existing) {
      map.set(key, row);
      continue;
    }
    // Fail-closed: a duplicate row can never weaken a restrictive permission flag.
    map.set(key, {
      ...existing,
      readOnly:
        existing.readOnly === true || row.readOnly === true
          ? true
          : existing.readOnly !== undefined && typeof existing.readOnly !== 'boolean'
            ? existing.readOnly
            : row.readOnly !== undefined && typeof row.readOnly !== 'boolean'
              ? row.readOnly
              : existing.readOnly ?? row.readOnly,
      enableWriteTools:
        existing.enableWriteTools === false || row.enableWriteTools === false
          ? false
          : existing.enableWriteTools !== undefined && typeof existing.enableWriteTools !== 'boolean'
            ? existing.enableWriteTools
            : row.enableWriteTools !== undefined && typeof row.enableWriteTools !== 'boolean'
              ? row.enableWriteTools
              : existing.enableWriteTools ?? row.enableWriteTools,
      rebuildEnabled:
        existing.rebuildEnabled === false || row.rebuildEnabled === false
          ? false
          : existing.rebuildEnabled !== undefined && typeof existing.rebuildEnabled !== 'boolean'
            ? existing.rebuildEnabled
            : row.rebuildEnabled !== undefined && typeof row.rebuildEnabled !== 'boolean'
              ? row.rebuildEnabled
              : existing.rebuildEnabled ?? row.rebuildEnabled,
    });
  }
  return map;
}

function applySpacePermissions(spec, rawRow) {
  if (!spec || spec.invalidConfig) return;
  // Never let a per-space row weaken a global enableWriteTools=false setting.
  let enableWriteTools = spec.enableWriteTools !== false;
  let readOnly = spec.readOnly === true;
  let rebuildEnabled = spec.rebuildEnabled !== false;

  if (rawRow && typeof rawRow === 'object' && !Array.isArray(rawRow)) {
    if (rawRow.readOnly !== undefined) {
      if (typeof rawRow.readOnly !== 'boolean' || rawRow.readOnly === true) {
        readOnly = true;
      }
    }
    if (rawRow.enableWriteTools !== undefined) {
      if (typeof rawRow.enableWriteTools !== 'boolean' || rawRow.enableWriteTools === false) {
        enableWriteTools = false;
      }
    }
    if (rawRow.rebuildEnabled !== undefined) {
      if (typeof rawRow.rebuildEnabled !== 'boolean' || rawRow.rebuildEnabled === false) {
        rebuildEnabled = false;
      }
    }
  }

  if (readOnly) {
    enableWriteTools = false;
    rebuildEnabled = false;
    spec.autoMemoryEnabled = false;
  } else if (!enableWriteTools) {
    rebuildEnabled = false;
  }

  spec.readOnly = readOnly;
  spec.enableWriteTools = enableWriteTools;
  spec.rebuildEnabled = rebuildEnabled;
}

async function stop(spaces, logger, preserve = new Set()) {
  const close = async handle => {
    try { await handle?.dispose(); }
    catch (error) { logger?.error?.('Steno shutdown: ' + error.message); }
  };
  await Promise.all(spaces.map(space => close(space.writer)));
  await Promise.all(spaces.filter(space => !preserve.has(space.backend)).map(space => close(space.backend)));
}

export class SpaceRegistry {
  #ctx;
  #env;
  #options;
  #deps;
  #runtime;
  #spaces = new Map();
  #lifetime = new AbortController();
  #raw;
  #bindings;
  #preferences;
  #previews = new Set();
  #revision = randomUUID();
  #sharedEmbedding = null;
  #closing;
  ready = Promise.resolve();

  constructor(ctx, options, deps = {}) {
    this.#ctx = ctx;
    this.#options = options;
    this.#env = deps.env ?? process.env;
    const raw = unwrapVolatile(options);
    const homeDir = deps.homeDir || homedir();
    const root = raw.workspaceDir || this.#env.STENO_WORKSPACE_DIR || join(homeDir, '.steno');
    const rootDir = resolve(root.replace(/^~(?=[\\/]|$)/, () => homeDir));
    this.#runtime = { homeDir, rootDir, baseDir: deps.baseDir };
    this.#preferences = loadPreferences(rootDir);
    this.#bindings = new SessionBindings(this.#runtime);
    this.#deps = { ...deps, ...this.#runtime, ctx, env: this.#env, logger: ctx.logger, signal: this.#lifetime.signal };
    this.config = resolveConfig(raw, this.#env, this.#runtime);
  }

  #assertReady() {
    if (this.#closing) throw new Error('Steno registry disposed');
  }

  list() {
    this.#assertReady();
    return [...this.#spaces.values()];
  }

  panelSpaces() {
    // Refresh generated display names even with no main session. A panel
    // lookup must not bind sessions or change their routes.
    this.#catalog();
    return this.list();
  }

  get(id) {
    this.#assertReady();
    const space = this.#spaces.get(id);
    if (!space) throw new Error('Unknown Steno space: ' + id);
    return space;
  }

  #select(session) {
    const spaces = this.list();
    // Revalidate the host object and path on every access, even with an
    // existing durable pin. Neither tool arguments nor panel state participate.
    const match = matchSession(spaces, session, this.#ctx.sessions);
    return this.#bindings.bind(session, () => {
      // The loader does not await updates. During planning a new binding
      // cannot silently fall through to the old default. Other roots stay live.
      for (const preview of this.#previews) {
        const candidate = matchSession(preview, session, this.#ctx.sessions);
        if (candidate.id !== match.id || candidate.invalidConfig !== match.invalidConfig) {
          throw new Error('[' + candidate.id + '] Steno space is being reconfigured');
        }
      }
      if (match.invalidConfig || match.id === 'default') return match;
      const path = workspaceKey(session.header.cwd);
      const root = match.workspaceDirs.filter(dir => {
        const key = workspaceKey(dir);
        return key === path || path.startsWith(key.endsWith(sep) ? key : key + sep);
      }).sort((a, b) => b.length - a.length)[0];
      // A separately registered child workspace has its own switch. An
      // ordinary subdirectory of a manually configured root still inherits it.
      const nested = workspaceKey(root) !== path && discoverWorkspaces(this.#ctx).workspaces
        .some(item => item.workspaceId && workspaceKey(item.path) === path);
      if (nested || preferenceFor(this.#preferences, root, match.id)?.enabled === false) return this.get('default');
      return match;
    }, this.#spaces);
  }

  bind(session) {
    try { this.#select(session); }
    catch (error) { this.#ctx.logger?.warn?.('Steno session: ' + error.message); }
  }

  route(session) {
    const space = this.#select(session);
    if (space.invalidConfig) throw new Error('[' + space.id + '] ' + space.fault);
    if (space.starting) throw new Error('[' + space.id + '] Steno backend starting');
    return space;
  }

  #catalog(input) {
    return workspaceCatalog(this.#ctx, this.#spaces, this.#preferences, this.#runtime.homeDir, input);
  }

  #active({ session, sessionHeader }, sessionId) {
    if (!sessionId) return { activeSessionSpace: null, sessionError: null };
    try {
      let space;
      if (session) space = this.#select(session);
      else if (sessionHeader) {
        const saved = this.#bindings.read(sessionId, sessionHeader.cwd);
        if (saved) space = this.#bindings.resolve(saved, this.#spaces);
      }
      if (space) return { activeSessionSpace: publicStatus(space), sessionError: null };
    } catch { /* Never substitute the current workspace preference for a missing pin. */ }
    return { activeSessionSpace: null, sessionError: {
      code: 'SESSION_UNAVAILABLE', message: '会话尚未绑定或原记忆库不可用。', field: 'sessionId',
    } };
  }

  activeSession(input = {}) {
    return { ok: true, ...this.#active(this.#catalog(input), input.sessionId) };
  }

  async overview(input = {}) {
    if (input.probe === true) {
      await Promise.all(this.list().map(async space => {
        if (space.starting || space.fault || space.paused) return;
        try { await space.check(AbortSignal.timeout(2500)); }
        catch { space.unreachable = true; }
      }));
    }
    const catalog = this.#catalog(input);
    return {
      ok: true, revision: this.#revision, currentWorkspaceKey: catalog.currentWorkspaceKey,
      workspaces: [...catalog.rows.values()], spaces: this.list().map(publicStatus),
      ...this.#active(catalog, input.sessionId),
    };
  }

  validateWorkspace(input) {
    return validateSelection(input, this.#runtime.homeDir, this.#catalog().rows);
  }

  #change(input, operation) {
    // Both kinds of RPC and volatile loader updates share a single writer.
    return this.#enqueue(async () => {
      if (typeof input?.enabled !== 'boolean') return failure('INVALID_REQUEST', '开关值须为布尔值。', 'enabled');
      if (input.revision !== undefined && input.revision !== this.#revision) {
        return failure('STALE_REVISION', '设置已经更改，请刷新后重试。', 'revision');
      }
      return operation(structuredClone(this.#preferences));
    }).catch(() => failure('SAVE_FAILED', '无法确认设置，请刷新并检查本机存储。', 'settings'));
  }

  setIndependent(input) {
    return this.#change(input, async preferences => {
      const { rows } = this.#catalog();
      const checked = validateSelection(input, this.#runtime.homeDir, rows);
      if (!checked.ok) return checked;
      const { directory, key, independentSpaceId, independentEnabled } = checked;
      const { enabled } = input;
      const spaceId = independentSpaceId ?? (enabled ? key : 'default');
      const restored = Boolean(enabled && independentSpaceId && !independentEnabled);
      const changed = enabled !== independentEnabled;
      if (changed) {
        if (!independentSpaceId && this.#spaces.has(key)) {
          return failure('CONFLICTING_SPACE', '已有其他库占用了这一工作区记录。', 'directory');
        }
        let record = preferenceFor(preferences, directory, spaceId);
        if (!record) {
          record = { id: spaceId, directory, generated: !independentSpaceId };
          preferences.bindings.push(record);
        }
        record.name = rows.get(key).name;
        record.enabled = enabled;
        if (!independentSpaceId) {
          const problem = await this.#update(this.#raw, preferences, spaceId);
          if (problem) return { ok: false, error: problem };
        } else {
          const space = this.get(spaceId);
          this.#save(preferences);
          applyPreferences(space, preferences, rows);
          // Do not tear down the backend or replace a writer with an open turn.
          void space.writer?.setPaused(space.paused);
        }
      }
      return { ok: true, revision: this.#revision, spaceId, enabled, changed, restored,
        effectiveFrom: 'new_session', existingSessionsUnchanged: true };
    });
  }

  setAutoMemory(input) {
    return this.#change(input, preferences => {
      const { spaceId, enabled } = input;
      const space = this.#spaces.get(spaceId);
      if (!space) return failure('UNKNOWN_SPACE', '记忆库不存在，请刷新。', 'spaceId');
      if (space.invalidConfig) return { ok: false, error: space.validationError };
      if (space.readOnly === true && enabled === true) {
        return failure('FORBIDDEN', '当前空间为只读状态，禁止开启自动记忆。', 'spaceId');
      }
      if (!space.writer) return failure('QUEUE_UNAVAILABLE', '本库的自动记忆队列不可用。', 'spaceId');
      if (enabled !== space.autoMemoryEnabled) {
        preferences.autoMemory[spaceId] = enabled;
        this.#save(preferences);
        try {
          void space.writer.setEnabled(enabled);
          space.autoMemoryEnabled = enabled;
        } catch {
          preferences.autoMemory[spaceId] = space.autoMemoryEnabled;
          this.#save(preferences);
          return failure('QUEUE_UNAVAILABLE', '本库的自动记忆队列不可用。', 'spaceId');
        }
      }
      return { ok: true, revision: this.#revision, spaceId, enabled };
    });
  }

  #save(preferences) {
    savePreferences(this.#runtime.rootDir, preferences);
    this.#preferences = preferences;
    this.#revision = randomUUID();
  }

  async forTool(session, owner, readSpace, name, signal) {
    const target = await core.authorizeRead(owner, readSpace, name, id => this.get(id), signal);
    if (this.route(session) !== owner || this.get(target.id) !== target) throw new Error('Steno binding changed');
    return target;
  }

  flushSession(session, disposing) {
    if (!session || this.#closing) return;
    // Each writer recognizes only the exact session object it captured.
    return Promise.all([...this.#spaces.values()].map(space => space.writer?.flushSession(session, disposing)));
  }

  capture(session, event) {
    try {
      const space = this.#select(session);
      if (!space.writer) throw new Error('[' + space.id + '] ' + (space.fault || 'auto memory unavailable'));
      return space.writer.capture(session, event);
    } catch (error) {
      const message = 'Steno auto_memory: ' + error.message;
      this.#ctx.logger?.error?.(message);
      return { ok: false, error: message };
    }
  }

  async #update(raw, preferences = this.#preferences, createdId, preview) {
    if (this.#closing) throw new Error('Steno registry disposed');
    const config = resolveConfig(raw, this.#env, this.#runtime);
    const options = composeSpaces(raw, preferences, this.#runtime.homeDir);
    const old = this.#spaces;
    const specs = await planSpaces(options, this.#env, { ...this.#runtime, runningSpaces: old });
    if (createdId) {
      const created = specs.find(spec => spec.id === createdId);
      if (created?.validationError) return created.validationError;
      if (!created) throw new Error('Steno workspace not created');
      this.#save(preferences);
    }
    const host = new Map(discoverWorkspaces(this.#ctx).workspaces.map(row => [directoryKey(row.path), row]));
    const rawById = collectRawSpaceRows(raw);
    const keep = new Set();
    const next = new Map();
    for (const spec of specs) {
      applyPreferences(spec, preferences, host);
      applySpacePermissions(spec, rawById.get(spec.id.toLowerCase()));
      const previous = old.get(spec.id);
      const { name, workspaceDirs, paused, autoMemoryEnabled, ...fixed } = spec;
      const signature = createHash('sha256').update(JSON.stringify(fixed)).digest('hex');
      if (previous && !previous.fault && !spec.fault && sameBackend(previous, spec)) {
        try {
          previous.backend?.assertRunning();
          if (signature === previous.signature) {
            if (paused) void previous.writer.setPaused(true);
            void previous.writer.setEnabled(autoMemoryEnabled);
            if (!paused) void previous.writer.setPaused(false);
            Object.assign(previous, { name, workspaceDirs, paused, autoMemoryEnabled });
            next.set(spec.id, previous);
            continue;
          }
          spec.backend = previous.backend;
          if (spec.backend) keep.add(spec.backend);
        } catch { /* Re-applying settings can restart a failed managed instance. */ }
      }
      spec.signature = signature;
      next.set(spec.id, spec);
    }
    const changed = [...old.values()].filter(space => space !== next.get(space.id));
    for (const space of changed) space.revoked = true;
    if (changed.length) await stop(changed, this.#ctx.logger, keep);
    this.#spaces = next;
    this.#raw = raw;
    this.#revision = randomUUID();
    this.config = config;
    this.#previews.delete(preview);
    // Start or maintain one host-owned shared 0.6B embedding server for multi-space managed runs.
    const managedSpaces = [...next.values()].filter(space => !space.fault && space.managed);
    const wantShared = shouldManageSharedEmbedding(managedSpaces, this.#env);
    const explicitShared = isSharedEmbeddingExplicit(this.#env);
    const desiredSpaces = managedSpaces.map(space => space.id).sort();
    let sharedEmbedding = null;
    let sharedEmbeddingError = null;
    if (wantShared && !this.#closing) {
      let alive = false;
      if (this.#sharedEmbedding) {
        try {
          this.#sharedEmbedding.assertRunning();
          alive = desiredSpaces.every(id => this.#sharedEmbedding.allowedSpaces.includes(id));
        } catch {
          alive = false;
        }
      }
      if (!alive) {
        if (this.#sharedEmbedding) {
          try { await this.#sharedEmbedding.dispose(); }
          catch (error) { this.#ctx.logger?.error?.('Steno shared embedding shutdown: ' + error.message); }
          this.#sharedEmbedding = null;
        }
        try {
          this.#sharedEmbedding = await startSharedEmbedding({
            ...this.#deps,
            allowedSpaces: desiredSpaces,
          });
        } catch (error) {
          sharedEmbeddingError = error.message;
          if (explicitShared) {
            this.#ctx.logger?.error?.('Steno shared embedding: ' + error.message);
          } else {
            this.#ctx.logger?.warn?.('Steno shared embedding unavailable, falling back to per-space embedding: ' + error.message);
          }
        }
      }
      sharedEmbedding = this.#sharedEmbedding;
    } else if (this.#sharedEmbedding) {
      try { await this.#sharedEmbedding.dispose(); }
      catch (error) { this.#ctx.logger?.error?.('Steno shared embedding shutdown: ' + error.message); }
      this.#sharedEmbedding = null;
    }
    // Publish the complete binding map before waiting for slow cold starts.
    await Promise.all([...next.values()].map(async space => {
      if (space === old.get(space.id) || this.#closing) return;
      space.starting = true;
      space.assertAvailable = () => {
        const prefix = '[' + space.id + '] ';
        if (space.revoked || this.#closing) throw new Error(prefix + 'Space binding expired');
        if (space.starting) throw new Error(prefix + 'Steno backend starting');
        if (space.fault) throw new Error(prefix + space.fault);
        if (space.managed) {
          // A child diagnostic may contain a private log path. Report the
          // trusted library ID directly, without relying on that path.
          try { space.backend.assertRunning(); }
          catch { throw new Error(prefix + 'Backend not running'); }
        }
      };
      space.observeStatus = (status, ok) => {
        if (ok) space.unreachable = false;
        else if (!status || status === 401 || status === 403) space.unreachable = true;
      };
      space.client = this.#deps.client && next.size === 1 && space.legacy
        ? this.#deps.client : new StenoClient(space, this.#deps);
      space.check = async signal => {
        const response = await space.client.request('health_check', {}, space, space.requestTimeoutMs, signal);
        space.unreachable = !response.ok || response.metadata?.health?.healthy !== true;
        if (space.unreachable) throw new Error(response.error || 'Steno [' + space.id + '] unhealthy');
      };
      space.checkHot = () => {
        try { verifyHotDirectory(space); }
        catch (error) { throw new Error('[' + space.id + '] Invalid hot directory: ' + error.message); }
      };
      space.hot = createHotLayerController(space, this.#ctx.logger);
      if (!space.fault) {
        // Capture complete turns during a cold start without sending before
        // the child's authenticated readiness handshake.
        const paused = space.paused;
        space.paused = true;
        try { space.writer = createAutoMemory(space, this.#deps); }
        catch (error) { space.fault = error.message; }
        space.paused = paused;
        try {
          if (!space.fault && space.managed && !space.backend) {
            if (wantShared && explicitShared && sharedEmbeddingError) {
              throw new Error('Shared embedding unavailable: ' + sharedEmbeddingError);
            }
            space.backend = await startBackend(space, { ...this.#deps, registry: this, sharedEmbedding });
          }
        } catch (error) { space.fault = error.message; }
      }
      space.starting = false;
      if (!this.#closing) void space.writer?.setPaused(space.paused);
      if (space.fault) this.#ctx.logger?.error?.('Steno [' + space.id + '] ' + space.fault);
    }));
  }

  #enqueue(operation) {
    const run = this.ready.catch(() => {}).then(() => {
      if (this.#closing) throw new Error('Steno registry disposed');
      return operation();
    });
    this.ready = run;
    return run;
  }

  update() {
    if (this.#closing) return this.#closing;
    let raw, preview, invalid;
    try {
      raw = structuredClone(unwrapVolatile(this.#options));
      if (this.#spaces.size) {
        const options = composeSpaces(raw, this.#preferences, this.#runtime.homeDir);
        preview = previewSpaces(options, this.#env, { ...this.#runtime, runningSpaces: this.#spaces });
        this.#previews.add(preview);
      }
    } catch (error) { invalid = error; }
    return this.#enqueue(async () => {
      try {
        if (invalid) throw invalid;
        await this.#update(raw, this.#preferences, undefined, preview);
      } catch (error) {
        // An unreadable top-level document is not permission to dispose
        // healthy backends or route their sessions to another space.
        this.#ctx.logger?.error?.('Steno settings not applied: ' + error.message);
        throw error;
      } finally {
        this.#previews.delete(preview);
      }
    });
  }

  dispose() {
    if (!this.#closing) {
      this.#lifetime.abort();
      this.#closing = this.ready.catch(() => {}).then(async () => {
        await stop([...this.#spaces.values()], this.#ctx.logger);
        if (this.#sharedEmbedding) {
          try { await this.#sharedEmbedding.dispose(); }
          catch (error) { this.#ctx.logger?.error?.('Steno shared embedding shutdown: ' + error.message); }
          this.#sharedEmbedding = null;
        }
      });
    }
    return this.#closing;
  }
}
