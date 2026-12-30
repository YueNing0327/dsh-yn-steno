/**
 * Isolated host-model bridge + real managed_backend.py direct auto-memory acceptance tests
 * (zero external npm dependencies; uses a minimal local `@deepseek-ai/dsh-llm` protocol double
 * via Node `module.registerHooks` when the optional DSH peer package is not installed).
 *
 * Verifies:
 * 1. `host-model-bridge.mjs` + `host-model.mjs` cleanly handle tool-less five-field JSON
 *    extraction, correction turns, and reject `stenoPrompt.session_id` mismatches.
 * 2. Real `managed_backend.py` subprocess spawned via `startBackend` in `hostModel` mode
 *    completes direct five-field `auto_memory` through `createAutoMemory` + `createHostModel`,
 *    writes verbatim transcript + `digest/direct/` summary (no standalone session summary),
 *    exposes `POST /direct_reextract` on the managed HTTP whitelist, and refuses host-session
 *    reuse with `BINDING_MISMATCH` without invoking the host LLM.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

import { createAutoMemory } from '../plugins/dsh-steno-plugin/package/lib/auto-memory.mjs';
import { startBackend } from '../plugins/dsh-steno-plugin/package/lib/backend.mjs';
import { StenoClient } from '../plugins/dsh-steno-plugin/package/lib/client.mjs';
import { createHostModel } from '../plugins/dsh-steno-plugin/package/lib/host-model-bridge.mjs';
import { planSpaces } from '../plugins/dsh-steno-plugin/package/lib/space-plan.mjs';
import { isolatedEnvironment, localModels } from './real-spaces-models.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..', '..');
const DEFAULT_STENO_PYTHON =
  process.env.STENO_TEST_PYTHON ||
  (process.env.VIRTUAL_ENV ? join(process.env.VIRTUAL_ENV, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python') : '');

// Minimal deterministic double for optional peer `@deepseek-ai/dsh-llm` when not installed in checkout.
const DSH_LLM_DOUBLE_URL = 'steno-test:///dsh-llm-double.mjs';
const DSH_LLM_DOUBLE_SOURCE = `
export const createSystemMessage = (text) => ({ role: 'system', content: [{ type: 'text', text }] });
export const createUserMessage = ({ source, content }) => ({ role: 'user', source, content });
export const createAssistantMessage = ({ source, content }) => ({ role: 'assistant', source, content });
export const createToolResultMessage = ({ callId, content, isError }) => ({
  role: 'tool', toolCallId: callId, content, isError: Boolean(isError),
});
export class BlockAssembler {
  constructor() {
    this._blocks = new Map();
    this.finish = { kind: 'unknown' };
    this.usage = {};
  }
  push(chunk) {
    if (chunk.type === 'text-delta') {
      const prev = this._blocks.get(chunk.index) || { type: 'text', text: '' };
      prev.text += chunk.text;
      this._blocks.set(chunk.index, prev);
    } else if (chunk.type === 'tool-call-delta') {
      const prev = this._blocks.get(chunk.index) || {
        type: 'tool-call', id: chunk.id, name: chunk.name, arguments: '',
      };
      if (chunk.id) prev.id = chunk.id;
      if (chunk.name) prev.name = chunk.name;
      prev.arguments += chunk.argumentsDelta || '';
      this._blocks.set(chunk.index, prev);
    } else if (chunk.type === 'usage') {
      this.usage = { ...this.usage, ...(chunk.usage || {}) };
    } else if (chunk.type === 'finish') {
      this.finish = chunk.reason || { kind: 'stop' };
    }
  }
  blocks() {
    return [...this._blocks.entries()].sort((a, b) => a[0] - b[0]).map(([, v]) => v);
  }
}
`;

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === '@deepseek-ai/dsh-llm') {
      try {
        return nextResolve(specifier, context);
      } catch {
        return { url: DSH_LLM_DOUBLE_URL, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url === DSH_LLM_DOUBLE_URL) {
      return { format: 'module', source: DSH_LLM_DOUBLE_SOURCE, shortCircuit: true };
    }
    return nextLoad(url, context);
  },
});

function createMiniCtx() {
  const services = new Map();
  const listeners = new Map();
  return {
    provide(name, value) {
      services.set(name, value);
    },
    get(name) {
      return services.get(name);
    },
    get sessions() {
      return services.get('sessions');
    },
    on(event, fn, opts) {
      const list = listeners.get(event) || [];
      if (opts?.prepend) list.unshift(fn);
      else list.push(fn);
      listeners.set(event, list);
      return () => {
        const cur = listeners.get(event) || [];
        const idx = cur.indexOf(fn);
        if (idx >= 0) cur.splice(idx, 1);
      };
    },
    emit(event, ...args) {
      for (const fn of [...(listeners.get(event) || [])]) fn(...args);
    },
  };
}

function workerIdentity(dataDir) {
  const lines = readFileSync(join(dataDir, 'control', 'backend.log'), 'utf8').split(/\r?\n/);
  return JSON.parse(lines.findLast((line) => line.startsWith('{"pid":')));
}

test('host-model-bridge verifies stenoPrompt session_id and supports tool-less five-field extraction', async (t) => {
  const ctx = createMiniCtx();
  const route = { provider: 'deepseek-account', model: 'fixture-five-field' };
  const session = {
    id: 'session-direct-unit',
    header: { cwd: 'isolated' },
    requestHeader: () => ({ config: route }),
    requestContext: () => route,
  };
  ctx.provide('sessions', { list: () => [session], get: (id) => (id === session.id ? session : undefined) });
  ctx.provide('deepseekAccount', {
    getState: async () => ({ status: 'credential-stored', links: { usageUrl: 'https://issuer.invalid/usage' } }),
    getDeviceIdentity: async () => ({ userId: 'synthetic-owner' }),
  });

  const llmCalls = [];
  ctx.provide('llm', {
    listProviders: () => [{ id: route.provider, name: 'DeepSeek Account' }],
    prepareCall: async (config) => ({
      config,
      async *stream(options) {
        llmCalls.push(options);
        assert.deepEqual(options.tools, []);
        assert.equal(options.sessionId, undefined);
        const reply = JSON.stringify([
          {
            item: '周会时间',
            text: '周会定在每周三上午十点。',
            target: [null],
            op: ['new'],
            src: [['u']],
          },
        ]);
        yield { type: 'text-delta', index: 0, text: reply };
        yield { type: 'finish', reason: { kind: 'stop' } };
      },
    }),
  });

  const bridge = createHostModel(ctx, { id: 'default' });
  t.after(() => bridge.dispose());
  await bridge.ready;
  const binding = bridge.finish(bridge.begin(session), session);
  const hashedSessionId = 'dsh-' + createHash('sha256').update(session.id).digest('hex').slice(0, 24);
  const payload = { request_id: 'req-direct-1', session_id: hashedSessionId };

  // 1. Mismatched prompt.session_id MUST be rejected before invoking host LLM.
  const mismatchSent = [];
  const mismatchRes = await bridge.deliver(binding, payload, new AbortController().signal, async (body) => {
    mismatchSent.push(body);
    if (body.stenoResume) return { ok: false, status: 409 };
    return {
      ok: true,
      metadata: {
        stenoPrompt: {
          request_id: body.request_id,
          session_id: 'dsh-forged-other-session',
          resume: 'tok-mismatch',
          body: { model: 'steno-host', stream: false, messages: [{ role: 'user', content: '{}' }] },
        },
      },
    };
  });
  assert.equal(mismatchRes.ok, false);
  assert.equal(llmCalls.length, 0);
  assert.equal(mismatchSent.length, 1);

  // 2. Matching prompt.session_id succeeds for tool-less five-field JSON extraction.
  const okSent = [];
  const okRes = await bridge.deliver(binding, payload, new AbortController().signal, async (body) => {
    okSent.push(body);
    if (body.stenoResume) return { ok: true, metadata: { committed: 1 } };
    return {
      ok: true,
      metadata: {
        stenoPrompt: {
          request_id: body.request_id,
          session_id: hashedSessionId,
          resume: 'tok-valid',
          body: {
            model: 'steno-host',
            stream: false,
            messages: [
              { role: 'system', content: '提取五字段' },
              {
                role: 'user',
                content: JSON.stringify({
                  turn: ['u', '2026-12-27T10:00:00+08:00', '每周三开周会'],
                  history: [],
                }),
              },
            ],
          },
        },
      },
    };
  });
  assert.equal(okRes.ok, true);
  assert.equal(llmCalls.length, 1);
  assert.equal(okSent.length, 2);
  const parsed = JSON.parse(okSent[1].completion.choices[0].message.content);
  assert.equal(parsed[0].item, '周会时间');
  assert.deepEqual(parsed[0].op, ['new']);
});

test(
  'real managed_backend.py + createAutoMemory + createHostModel direct five-field E2E and reextract isolation',
  { skip: !existsSync(DEFAULT_STENO_PYTHON) && 'Steno Python runtime not found' },
  async (t) => {
    const root = mkdtempSync(join(tmpdir(), 'steno-host-direct-e2e-'));
    const ctx = createMiniCtx();
    const models = await localModels();
    const route = { provider: 'deepseek-account', model: 'fixture-direct-model' };
    const sessionEvents = [];
    const session = {
      id: randomUUID(),
      seq: 0,
      header: { cwd: root },
      requestHeader: () => ({ config: route }),
      requestContext: () => route,
      snapshotEvents: (fromSeq = 0) => sessionEvents.filter((event) => event.seq >= (fromSeq ?? 0)),
    };

    const stats = {
      hostCalls: 0,
      continuations: 0,
      promptSessions: [],
      autoMemoryResponses: [],
    };
    ctx.provide('deepseekAccount', {
      getState: async () => ({ status: 'credential-stored', links: { usageUrl: 'https://issuer.invalid/usage' } }),
      getDeviceIdentity: async () => ({ userId: 'isolated-e2e-user' }),
    });
    ctx.provide('sessions', { list: () => [session], get: (id) => (id === session.id ? session : undefined) });
    ctx.provide('llm', {
      listProviders: () => [{ id: route.provider, name: 'DeepSeek Account' }],
      prepareCall: async (config) => ({
        config,
        async *stream(options) {
          assert.deepEqual(config, route);
          assert.equal(options.sessionId, undefined);
          assert.equal(options.purpose, 'steno-auto-memory');
          assert.deepEqual(options.tools, []);
          stats.hostCalls += 1;
          const userMsg = options.messages.find((m) => m.role === 'user');
          const rawText = userMsg.content.map((b) => b.text).join('');
          const orderPayload = JSON.parse(rawText);
          assert.match(orderPayload.turn[2], /HOSTDIRECTMARKER/);
          const actions = [
            {
              item: 'HOSTDIRECTMARKER计划',
              text: '已通过宿主模型直写提取 HOSTDIRECTMARKER 长期摘要。',
              target: [null],
              op: ['new'],
              src: [['u']],
            },
          ];
          yield { type: 'text-delta', index: 0, text: JSON.stringify(actions) };
          yield { type: 'finish', reason: { kind: 'stop' } };
        },
      }),
    });

    const env = isolatedEnvironment(root, resolve(DEFAULT_STENO_PYTHON), models.base);
    // Remove LLM_*/OPENAI_* so startBackend activates hostModel mode!
    for (const key of Object.keys(env)) {
      if (/^(LLM_|OPENAI_)/.test(key)) delete env[key];
    }
    const deps = { ctx, env, rootDir: env.STENO_WORKSPACE_DIR, homeDir: env.HOME };

    let space;
    t.after(async () => {
      try {
        await space?.writer?.dispose();
        if (space?.backend) {
          await space.backend.dispose();
        }
      } finally {
        await models.close();
        rmSync(root, { recursive: true, force: true, maxRetries: 8, retryDelay: 50 });
      }
    });

    [space] = await planSpaces({ autoMemoryInterval: 1, autoDreamEnabled: true }, env, deps);
    // backend.mjs spawns with `-I` (isolated mode ignores PYTHONPATH), so wrap spawnImpl in this
    // isolated test ONLY to load repo/reme without modifying the installed venv.
    const repoSpawn = (exe, args, options) => {
      const scriptIdx = args.findIndex((a) => a.endsWith('managed_backend.py'));
      if (scriptIdx >= 0) {
        const scriptPath = args[scriptIdx];
        const settingsArg = args[scriptIdx + 1];
        const bootstrapCode =
          `import runpy, sys; sys.path.insert(0, ${JSON.stringify(REPO_ROOT)}); ` +
          `sys.argv = [${JSON.stringify(scriptPath)}, ${JSON.stringify(settingsArg)}]; ` +
          `runpy.run_path(${JSON.stringify(scriptPath)}, run_name="__main__")`;
        return spawn(exe, ['-I', '-B', '-X', 'utf8', '-c', bootstrapCode], options);
      }
      return spawn(exe, args, options);
    };

    space.backend = await startBackend(space, { ...deps, spawnImpl: repoSpawn });
    assert(space.backend.hostModel);
    assert.equal(space.backend.dreamEnabled, false);
    assert.equal(workerIdentity(space.dataDir).dream, false);

    space.client = new StenoClient(space, {
      async fetchImpl(url, init) {
        assert.equal(new URL(url).origin, space.endpoint);
        const res = await fetch(url, init);
        if (url.endsWith('/auto_memory')) {
          const body = await res.clone().json().catch(() => null);
          const meta = body?.metadata && typeof body.metadata === 'object' ? body.metadata : {};
          const modelMeta = meta.model && typeof meta.model === 'object' ? meta.model : null;
          stats.autoMemoryResponses.push({
            httpStatus: res.status,
            success: body?.success ?? null,
            hasStenoPrompt: Boolean(meta.stenoPrompt),
            errorCode: meta.errorCode ?? null,
            completedExtraction: meta.completed_extraction ?? null,
            mode: meta.mode ?? null,
            scanStats: meta.scan_stats ?? null,
            queueStats: meta.queue_stats ?? null,
            enqueuedCount: Array.isArray(meta.enqueued_orders) ? meta.enqueued_orders.length : null,
            pendingCount: Array.isArray(meta.pending_orders) ? meta.pending_orders.length : null,
            committedCount: Array.isArray(meta.committed_records) ? meta.committed_records.length : null,
            model: modelMeta
              ? {
                  available: modelMeta.available ?? null,
                  providerSource: modelMeta.providerSource ?? null,
                  isHostModel: modelMeta.isHostModel ?? null,
                  errorCode: modelMeta.errorCode ?? null,
                  reason: modelMeta.reason ?? null,
                }
              : null,
          });
          if (meta.stenoPrompt) {
            stats.continuations += 1;
            stats.promptSessions.push(meta.stenoPrompt.session_id);
          }
        }
        return res;
      },
    });
    space.writer = createAutoMemory(space, deps);

    // 1. Capture a real user/assistant turn -> flows through HostTransport + direct_auto_memory_step!
    // Provide monotonic integer seq and a whole-second past timestamp matching real DSH SessionStore
    // events so sub-second JS Date.now() cannot exceed Python's whole-second now_iso() cutoff.
    const turnTime = Math.floor(Date.now() / 1000) * 1000 - 5000;
    const capture = (type, data) => {
      const eventSeq = session.seq + 1;
      session.seq = eventSeq;
      const event = { type, data, seq: eventSeq, time: turnTime };
      sessionEvents.push(event);
      return space.writer.capture(session, event);
    };
    capture('turn/start', { turn: 1 });
    capture('user/message', { source: { kind: 'user' }, content: '记住 HOSTDIRECTMARKER 下月三号提交里程碑。' });
    capture('assistant/message', { message: { source: route, content: '好的，已记下。' } });
    await setImmediate();
    const res = await capture('turn/end', { turn: 1, reason: { kind: 'completed' } });
    assert.equal(res.ok, true, JSON.stringify({ res, stats }));

    const writerStatus = space.writer.status();
    assert.equal(writerStatus.pendingCount, 0);
    assert.equal(writerStatus.delivered, 1);
    assert.equal(writerStatus.autoMemoryState, 'running');
    if (stats.hostCalls === 0) {
      // Safe local-only diagnostic: redacted codes, queue stats, and reasons (no credentials/text).
      const [diagQueue, diagCap] = await Promise.all([
        space.client.request('direct_queue', { action: 'stats', spaceId: 'default' }, space, 15000).catch(() => null),
        space.client
          .request('direct_queue', { action: 'capability', spaceId: 'default' }, space, 15000)
          .catch(() => null),
      ]);
      const diagnostic = {
        writerStatus: {
          delivered: writerStatus.delivered,
          pendingCount: writerStatus.pendingCount,
          pendingBatches: writerStatus.pendingBatches,
          quarantinedBatches: writerStatus.quarantinedBatches,
          autoMemoryState: writerStatus.autoMemoryState,
          lastError: writerStatus.lastError,
        },
        continuations: stats.continuations,
        autoMemoryResponses: stats.autoMemoryResponses,
        directQueueStats: diagQueue?.metadata?.queueStats ?? {
          ok: diagQueue?.ok ?? null,
          status: diagQueue?.status ?? null,
          errorCode: diagQueue?.metadata?.errorCode ?? null,
        },
        modelCapability: diagCap?.metadata
          ? {
              autoMemory: diagCap.metadata.autoMemory
                ? {
                    available: diagCap.metadata.autoMemory.available,
                    providerSource: diagCap.metadata.autoMemory.providerSource,
                    errorCode: diagCap.metadata.autoMemory.errorCode,
                    reason: diagCap.metadata.autoMemory.reason,
                  }
                : null,
              reextract: diagCap.metadata.reextract
                ? {
                    available: diagCap.metadata.reextract.available,
                    providerSource: diagCap.metadata.reextract.providerSource,
                    errorCode: diagCap.metadata.reextract.errorCode,
                    reason: diagCap.metadata.reextract.reason,
                  }
                : null,
            }
          : null,
      };
      console.error('[host-direct-bridge diagnostic: hostCalls=0]', JSON.stringify(diagnostic));
      assert.equal(stats.hostCalls, 1, `hostCalls=0 diagnostic: ${JSON.stringify(diagnostic)}`);
    }
    assert.equal(stats.hostCalls, 1);
    assert.equal(stats.continuations, 1);
    assert.equal(models.stats.completions, 0);

    const hashedSid = 'dsh-' + createHash('sha256').update(session.id).digest('hex').slice(0, 24);
    assert.deepEqual(stats.promptSessions, [hashedSid]);

    // Verify verbatim transcript + direct five-field summary written, zero standalone session summaries!
    const memRoot = join(space.dataDir, 'memory');
    const transcriptFile = join(memRoot, 'session', 'dialog', `${hashedSid}.jsonl`);
    assert(existsSync(transcriptFile), 'verbatim transcript must exist');
    assert(readFileSync(transcriptFile, 'utf8').includes('HOSTDIRECTMARKER'));

    const digestDirectDir = join(memRoot, 'digest', 'direct');
    const directFiles = readdirSync(digestDirectDir, { recursive: true }).filter((f) => String(f).endsWith('.md'));
    assert.equal(directFiles.length, 1, `expected 1 direct summary, got ${directFiles}`);
    assert(readFileSync(join(digestDirectDir, String(directFiles[0])), 'utf8').includes('HOSTDIRECTMARKER'));

    // No standalone daily/<YYYY-MM-DD>/<session>.md directory created!
    const dailyEntries = readdirSync(join(memRoot, 'daily'), { withFileTypes: true });
    assert.equal(
      dailyEntries.filter((e) => e.isDirectory()).length,
      0,
      'must not create standalone daily/<date>/ session summary directories',
    );

    // 2. Verify POST /direct_reextract is reachable via managed HTTP whitelist and REFUSES host-session reuse!
    const preview = await space.client.request(
      'direct_reextract',
      { action: 'preview', spaceId: 'default', mode: 'model' },
      space,
      30000,
    );
    assert.equal(preview.ok, true, JSON.stringify(preview));
    assert.equal(preview.metadata.canStart, false);
    assert.equal(preview.metadata.modelAvailable, false);
    assert.equal(preview.metadata.modelErrorCode, 'BINDING_MISMATCH');

    const startReextract = await space.client.request(
      'direct_reextract',
      {
        action: 'start',
        spaceId: 'default',
        previewId: preview.metadata.previewId,
        confirmRealModel: true,
        wait: true,
      },
      space,
      30000,
    );
    assert.equal(startReextract.ok, false);
    assert.equal(startReextract.metadata.errorCode, 'BINDING_MISMATCH');
    assert.equal(startReextract.metadata.liveStoreUntouched, true);
    // Host LLM was NEVER invoked by direct_reextract!
    assert.equal(stats.hostCalls, 1);

    // 2.5. Verify POST /direct_queue is exposed on managed HTTP whitelist (no 404), enforces
    //      spaceId, blocks submit_receipt, and never allows host-session hijack on retry_pending!
    const qStats = await space.client.request('direct_queue', { action: 'stats', spaceId: 'default' }, space, 30000);
    assert.equal(qStats.ok, true, JSON.stringify(qStats));
    assert.equal(qStats.metadata.spaceId, 'default');
    assert.equal(qStats.metadata.queueStats.pending, 0);

    const qSubmit = await space.client.request(
      'direct_queue',
      { action: 'submit_receipt', spaceId: 'default' },
      space,
      30000,
    );
    assert.equal(qSubmit.ok, false);
    assert.equal(qSubmit.metadata.errorCode, 'FORBIDDEN_ACTION');

    const qWrongSpace = await space.client.request(
      'direct_queue',
      { action: 'stats', spaceId: 'other-space' },
      space,
      30000,
    );
    assert.equal(qWrongSpace.ok, false);
    assert.equal(qWrongSpace.metadata.errorCode, 'SPACE_MISMATCH');

    const qRetry = await space.client.request(
      'direct_queue',
      { action: 'retry_pending', spaceId: 'default' },
      space,
      30000,
    );
    assert.equal(qRetry.ok, true, JSON.stringify(qRetry));
    assert.equal(qRetry.metadata.processed, 0);
    assert.equal(stats.hostCalls, 1);

    // 3. Clean shutdown check.
    await space.writer.dispose();
    space.writer = null;
    await space.backend.dispose();
    space.backend = null;
    assert.doesNotMatch(
      readFileSync(join(space.dataDir, 'control', 'backend.log'), 'utf8'),
      /Task was destroyed|was never awaited|never retrieved|Application shutdown failed/,
    );
  },
);

test(
  'real managed_backend.py + default 4-turn interval merges 4 turns into 1 host LLM call with non-lowest thinking tier',
  { skip: !existsSync(DEFAULT_STENO_PYTHON) && 'Steno Python runtime not found' },
  async (t) => {
    const root = mkdtempSync(join(tmpdir(), 'steno-4turn-merged-e2e-'));
    const ctx = createMiniCtx();
    const models = await localModels();
    const route = { provider: 'deepseek-account', model: 'fixture-batch-model' };
    const sessionEvents = [];
    const session = {
      id: randomUUID(),
      seq: 0,
      header: { cwd: root },
      requestHeader: () => ({ config: route }),
      requestContext: () => route,
      snapshotEvents: (fromSeq = 0) => sessionEvents.filter((event) => event.seq >= (fromSeq ?? 0)),
    };
    const seen = [];

    ctx.provide('deepseekAccount', {
      getState: async () => ({ status: 'credential-stored', links: { usageUrl: 'https://issuer.invalid/usage' } }),
      getDeviceIdentity: async () => ({ userId: 'merged-4turn-user' }),
    });
    ctx.provide('sessions', { list: () => [session], get: (id) => (id === session.id ? session : undefined) });
    ctx.provide('llm', {
      listProviders: () => [{ id: 'deepseek-account', name: 'DeepSeek Account' }],
      prepareCall: async (config, _signal, select) => ({
        config: {
          ...config,
          ...(select ? select({}, { reasoning: { efforts: [{ id: 'off' }, { id: 'low' }, { id: 'medium' }, { id: 'high' }] } }) : {}),
        },
        async *stream(options) {
          const userMsg = options.messages.find((m) => m.role === 'user');
          const orderPayload = JSON.parse(userMsg.content.map((b) => b.text).join(''));
          seen.push({
            provider: options.provider,
            model: options.model,
            reasoningEffort: options.reasoningEffort,
            turns: orderPayload.turns,
          });
          const reply = [
            [],
            [{ item: '代码规范', text: '新脚本统一采用 UTF-8 无 BOM 编码。', target: [null], op: ['new'], src: [['u']] }],
            [],
            [{ item: '巡检时间', text: '每周五下午五点执行例行巡检。', target: [null], op: ['new'], src: [['u']] }],
          ];
          yield { type: 'text-delta', index: 0, text: JSON.stringify(reply) };
          yield { type: 'finish', reason: { kind: 'stop' } };
        },
      }),
    });

    const env = isolatedEnvironment(root, resolve(DEFAULT_STENO_PYTHON), models.base);
    for (const key of Object.keys(env)) {
      if (/^(LLM_|OPENAI_)/.test(key)) delete env[key];
    }
    const deps = { ctx, env, rootDir: env.STENO_WORKSPACE_DIR, homeDir: env.HOME };

    let space;
    t.after(async () => {
      try {
        await space?.writer?.dispose();
        if (space?.backend) await space.backend.dispose();
      } finally {
        await models.close();
        rmSync(root, { recursive: true, force: true, maxRetries: 8, retryDelay: 50 });
      }
    });

    [space] = await planSpaces({}, env, deps);
    assert.equal(space.autoMemoryInterval, 4);

    const repoSpawn = (exe, args, options) => {
      const scriptIdx = args.findIndex((a) => a.endsWith('managed_backend.py'));
      if (scriptIdx >= 0) {
        const scriptPath = args[scriptIdx];
        const settingsArg = args[scriptIdx + 1];
        const bootstrapCode =
          `import runpy, sys; sys.path.insert(0, ${JSON.stringify(REPO_ROOT)}); ` +
          `sys.argv = [${JSON.stringify(scriptPath)}, ${JSON.stringify(settingsArg)}]; ` +
          `runpy.run_path(${JSON.stringify(scriptPath)}, run_name="__main__")`;
        return spawn(exe, ['-I', '-B', '-X', 'utf8', '-c', bootstrapCode], options);
      }
      return spawn(exe, args, options);
    };

    space.backend = await startBackend(space, { ...deps, spawnImpl: repoSpawn });
    space.client = new StenoClient(space);
    space.check = async () => true;
    space.writer = createAutoMemory(space, { env, logger: { info() {}, warn() {}, error() {} } });
    await space.backend.hostModel.ready;

    const utterances = [
      '先帮我看看这段日志。',
      '新脚本统一采用 UTF-8 无 BOM 编码。',
      '好的明白。',
      '每周五下午五点执行例行巡检。',
    ];
    const baseTime = Math.floor(Date.now() / 1000) * 1000 - 60000;
    const capture = (type, data, time) => {
      const eventSeq = session.seq + 1;
      session.seq = eventSeq;
      const event = { type, data, seq: eventSeq, time };
      sessionEvents.push(event);
      return space.writer.capture(session, event);
    };
    for (let i = 0; i < utterances.length; i++) {
      const turnTime = baseTime + i * 5000;
      capture('turn/start', { turn: i + 1 }, turnTime);
      capture('user/message', { source: { kind: 'user' }, content: utterances[i] }, turnTime + 1000);
      capture('assistant/message', { message: { source: route, content: '收到。' } }, turnTime + 2000);
      await setImmediate();
      const res = await capture('turn/end', { turn: i + 1, reason: { kind: 'completed' } }, turnTime + 3000);
      assert.equal(res.ok, true, JSON.stringify({ turn: i + 1, res }));
      if (i < 3) {
        assert.equal(seen.length, 0, `turn ${i + 1} must stay buffered before 4-turn delivery`);
      }
    }

    // All 4 turns MUST be delivered and merged into EXACTLY ONE host LLM call!
    assert.equal(seen.length, 1);
    assert.equal(seen[0].provider, route.provider);
    assert.equal(seen[0].model, route.model);
    assert.equal(seen[0].reasoningEffort, 'medium');
    assert.equal(seen[0].turns.length, 4);

    const directDir = join(space.dataDir, 'memory', 'digest', 'direct');
    const mdFiles = readdirSync(directDir, { recursive: true }).filter((f) => String(f).endsWith('.md'));
    assert.equal(mdFiles.length, 2);
  },
);
