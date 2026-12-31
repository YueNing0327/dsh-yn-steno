import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { apply, SpaceRegistry } from '../index.mjs';
import { startBackend } from '../plugins/dsh-steno-plugin/package/lib/backend.mjs';
import {
  createRebuildGatewayLogic,
  REBUILD_SERVICE_NAME,
} from '../plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..', '..');

function createMockHost(sessionsList = []) {
  const sessionsMap = new Map(sessionsList.map((s) => [s.id, s]));
  const tools = new Map();
  const provided = new Map();
  const events = new Map();
  const serviceClasses = new Map();
  const logs = { info: [], warn: [], error: [] };

  const ctx = {
    sessions: {
      get: (id) => sessionsMap.get(id),
      list: () => [...sessionsMap.values()],
    },
    tools: {
      register(tool) {
        tools.set(tool.name, tool);
        return () => tools.delete(tool.name);
      },
      has: (name) => tools.has(name),
    },
    logger: {
      info: (m) => logs.info.push(String(m)),
      warn: (m) => logs.warn.push(String(m)),
      error: (m) => logs.error.push(String(m)),
    },
    effect: (fn) => fn(),
    on(eventName, handler) {
      if (!events.has(eventName)) events.set(eventName, []);
      events.get(eventName).push(handler);
      return () => {};
    },
    emit() {},
    provide: (key, value) => provided.set(key, value),
    get: (key) => (key === 'sessions' ? ctx.sessions : provided.get(key)),
    async plugin(ServiceClass) {
      const probe = new ServiceClass(ctx);
      serviceClasses.set(probe.serviceName, ServiceClass);
    },
  };

  function callService(serviceName, method, input, invocation = undefined) {
    const Cls = serviceClasses.get(serviceName);
    assert.ok(Cls, `Service not mounted: ${serviceName}`);
    const scopedCtx = Object.create(ctx);
    if (invocation !== undefined) scopedCtx.invocation = invocation;
    const instance = new Cls(scopedCtx);
    return instance[method](input);
  }

  return { ctx, sessionsMap, tools, provided, events, serviceClasses, logs, callService };
}

function makeFakeProtocol() {
  return {
    TypertRemoteService: class {
      constructor(ctx, serviceName) {
        this.ctx = ctx;
        this.serviceName = serviceName;
      }
    },
    Remote: () => () => {},
  };
}

function createExternalSpaceRow(root, id, port, extra = {}) {
  const dataDir = join(root, 'spaces', id);
  const memDir = join(dataDir, 'memory');
  const hotDir = join(dataDir, 'hot');
  const ctrlDir = join(dataDir, 'control');
  const cwdDir = join(root, 'workdirs', id);
  const tokenFile = join(ctrlDir, 'instance-token');
  const token = randomBytes(32).toString('hex');

  mkdirSync(memDir, { recursive: true });
  mkdirSync(hotDir, { recursive: true });
  mkdirSync(ctrlDir, { recursive: true });
  mkdirSync(cwdDir, { recursive: true });
  writeFileSync(join(hotDir, 'rules.json'), '[]\n', 'utf8');
  writeFileSync(join(hotDir, 'persona.json'), '[]\n', 'utf8');
  writeFileSync(tokenFile, `${token}\n`, 'utf8');

  return {
    row: {
      id,
      name: `Space ${id}`,
      managed: false,
      endpoint: `http://127.0.0.1:${port}`,
      dataDir,
      hotDir,
      tokenFile,
      workspaceDirs: [cwdDir],
      autoMemoryEnabled: false,
      ...extra,
    },
    cwdDir,
    token,
    memDir,
  };
}

const OWNER_INV = { peer: { principal: { kind: 'owner' } } };
const GUEST_INV = { peer: { principal: { kind: 'guest' } } };

test('read-only spaces enforce consistent denial across capability, stenoRebuild routes, steno_write, and setAutoMemory', async (t) => {
  const root = mkdtempSync(join(tmpdir(), 'steno-gw-ro-'));
  t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 6 }));

  const spDefault = createExternalSpaceRow(root, 'default', 38101, { enableWriteTools: true });
  const spWritable = createExternalSpaceRow(root, 'ws-rw', 38102, { enableWriteTools: true });
  const spNoWrite = createExternalSpaceRow(root, 'ws-ro-tools', 38103, { enableWriteTools: false });
  const spReadOnly = createExternalSpaceRow(root, 'ws-ro-flag', 38104, { readOnly: true, autoMemoryEnabled: true });
  const spNoRebuild = createExternalSpaceRow(root, 'ws-no-rebuild', 38105, { rebuildEnabled: false });
  const spMalformed = createExternalSpaceRow(root, 'ws-malformed', 38106, {
    enableWriteTools: 'yes',
    readOnly: 0,
    rebuildEnabled: 'true',
  });

  const allSpaces = [spDefault, spWritable, spNoWrite, spReadOnly, spNoRebuild, spMalformed];
  const makeSession = (id, cwd, extraHeader = {}) => ({
    id,
    header: { id, cwd, origin: 'user', delegationDepth: 0, ...extraHeader },
  });

  const sessDefault = makeSession('sess-default', spDefault.cwdDir);
  const sessRW = makeSession('sess-rw', spWritable.cwdDir);
  const sessNoWrite = makeSession('sess-ro-tools', spNoWrite.cwdDir);
  const sessRO = makeSession('sess-ro-flag', spReadOnly.cwdDir);
  const sessNoRebuild = makeSession('sess-no-rebuild', spNoRebuild.cwdDir);
  const sessMalformed = makeSession('sess-malformed', spMalformed.cwdDir);
  const sessSub = makeSession('sess-sub', spWritable.cwdDir, { origin: 'subagent', delegationDepth: 1 });
  const sessDel = makeSession('sess-del', spWritable.cwdDir, { origin: 'user', delegationDepth: 1 });

  const host = createMockHost([
    sessDefault, sessRW, sessNoWrite, sessRO, sessNoRebuild, sessMalformed, sessSub, sessDel,
  ]);
  const backendHits = [];

  await apply(
    host.ctx,
    {
      workspaceDir: join(root, 'runtime'),
      enableMemoryPanel: false,
      enableRebuild: true,
      spaces: allSpaces.map((s) => s.row),
    },
    {
      homeDir: root,
      baseDir: join(root, 'profile'),
      env: {},
      defineTool: (d) => d,
      rebuild: { protocol: makeFakeProtocol() },
      async fetchImpl(url, init) {
        const parsed = new URL(url);
        const job = parsed.pathname.slice(1);
        const body = JSON.parse(init.body || '{}');
        backendHits.push({ origin: parsed.origin, job, body });
        if (job === 'health_check') {
          return Response.json({ success: true, answer: 'ok', metadata: { health: { healthy: true } } });
        }
        if (job === 'direct_reextract' && body.action === 'preview') {
          return Response.json({
            success: true,
            answer: 'preview ready',
            metadata: {
              ok: true,
              spaceId: body.spaceId,
              previewId: `prv_${body.spaceId}_001`,
              mode: 'llm',
              realModelAllowed: true,
              willInvokeRealModel: true,
              canStart: true,
              sources: { authorizedTurns: 2, sessionFiles: 1, revokedTurns: 0 },
              protection: { protectedCount: 0, manualNotesCount: 0, unsourcedNotesCount: 0 },
              impact: { existingManagedDirectCount: 0 },
            },
          });
        }
        return Response.json({ success: true, answer: 'ok', metadata: { ok: true, spaceId: body.spaceId } });
      },
    },
  );
  const registry = host.provided.get('stenoMemory').registry;
  t.after(() => registry.dispose());

  // 1. Every read-only / non-rebuildable space MUST report writable=false, canRebuild=false AND reject ALL rebuild actions with FORBIDDEN
  for (const [label, sess] of [
    ['enableWriteTools:false', sessNoWrite],
    ['readOnly:true', sessRO],
    ['rebuildEnabled:false', sessNoRebuild],
    ['malformed non-boolean permissions', sessMalformed],
  ]) {
    const cap = await host.callService(REBUILD_SERVICE_NAME, 'capability', { sessionId: sess.id }, OWNER_INV);
    assert.equal(cap.ok, true, `${label}: capability should succeed`);
    assert.equal(cap.data.writable, false, `${label}: capability.writable must be false`);
    assert.equal(cap.data.canRebuild, false, `${label}: capability.canRebuild must be false`);

    for (const payload of [
      { sessionId: sess.id, action: 'preview' },
      { sessionId: sess.id, action: 'start', previewId: 'prv_123456', confirmRealModel: true },
      { sessionId: sess.id, action: 'status' },
      { sessionId: sess.id, action: 'rollback', jobId: 'job_123456' },
    ]) {
      const res = await host.callService(REBUILD_SERVICE_NAME, 'rebuild', payload, OWNER_INV);
      assert.equal(res.ok, false, `${label} ${payload.action} must fail`);
      assert.equal(res.status, 403, `${label} ${payload.action} must return 403`);
      assert.equal(res.error.code, 'FORBIDDEN', `${label} ${payload.action} must return FORBIDDEN`);
    }
  }

  // 2. readOnly:true also disables autoMemoryEnabled and rejects setAutoMemory(enabled:true)
  assert.equal(registry.get('ws-ro-flag').autoMemoryEnabled, false);
  const toggleRO = await registry.setAutoMemory({ spaceId: 'ws-ro-flag', enabled: true });
  assert.equal(toggleRO.ok, false);
  assert.equal(toggleRO.error.code, 'FORBIDDEN');

  // 3. steno_write and steno_hot_write tools MUST ALSO reject read-only spaces without hitting backend
  const writeTool = host.tools.get('steno_write');
  const hotWriteTool = host.tools.get('steno_hot_write');
  assert.ok(writeTool, 'steno_write tool should be registered');
  assert.ok(hotWriteTool, 'steno_hot_write tool should be registered');
  for (const sess of [sessNoWrite, sessRO, sessMalformed]) {
    await assert.rejects(
      writeTool.execute(
        { title: 'Blocked Note', summary: 'Should never be written to read-only space.' },
        { agent: { session: sess }, signal: new AbortController().signal },
      ),
      /enabled local Steno space|rejected/i,
    );
    await assert.rejects(
      hotWriteTool.execute(
        { title: 'Blocked Hot', rule: 'Should never be written to read-only space.' },
        { agent: { session: sess }, signal: new AbortController().signal },
      ),
      /read-only|disabled/i,
    );
  }

  // 4. Cross-space, missing confirmation, non-owner, subagent, delegated, parameter injection ALL reject before hitting backend
  assert.equal((await host.callService(REBUILD_SERVICE_NAME, 'capability', { sessionId: sessRW.id }, GUEST_INV)).error.code, 'FORBIDDEN');
  assert.equal((await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sessRW.id, action: 'preview' }, undefined)).error.code, 'FORBIDDEN');
  assert.equal((await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sessSub.id, action: 'preview' }, OWNER_INV)).error.code, 'FORBIDDEN');
  assert.equal((await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sessDel.id, action: 'preview' }, OWNER_INV)).error.code, 'FORBIDDEN');

  const capCross = await host.callService(REBUILD_SERVICE_NAME, 'capability', { sessionId: sessRW.id, expectedSpaceId: 'default' }, OWNER_INV);
  assert.equal(capCross.ok, true);
  assert.equal(capCross.data.canRebuild, false);
  const revCross = await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sessRW.id, action: 'preview', expectedSpaceId: 'default' }, OWNER_INV);
  assert.equal(revCross.ok, false);
  assert.equal(revCross.status, 403);
  assert.equal(revCross.error.code, 'CROSS_SPACE_DENIED');

  for (const badConfirm of [{}, { confirmRealModel: false }, { confirmRealModel: 'true' }]) {
    const res = await host.callService(
      REBUILD_SERVICE_NAME,
      'rebuild',
      { sessionId: sessRW.id, action: 'start', previewId: 'prv_abc123', ...badConfirm },
      OWNER_INV,
    );
    assert.equal(res.ok, false);
    assert.equal(res.status, 400);
    assert.equal(res.error.code, 'MODEL_CONFIRMATION_REQUIRED');
  }

  for (const injected of [{ spaceId: 'default' }, { mode: 'queue_only' }, { path: 'a.md' }, { endpoint: 'http://127.0.0.1:9' }]) {
    const res = await host.callService(
      REBUILD_SERVICE_NAME,
      'rebuild',
      { sessionId: sessRW.id, action: 'preview', ...injected },
      OWNER_INV,
    );
    assert.equal(res.ok, false);
    assert.equal(res.status, 400);
    assert.equal(res.error.code, 'INVALID_REQUEST');
  }

  assert.equal(backendHits.length, 0, 'Zero backend requests may fire for any denied request');

  // 5. Writable space succeeds on real preview AND cross-space previewId replay is blocked
  const capRW = await host.callService(REBUILD_SERVICE_NAME, 'capability', { sessionId: sessRW.id, expectedSpaceId: 'ws-rw' }, OWNER_INV);
  assert.equal(capRW.ok, true);
  assert.equal(capRW.data.writable, true);
  assert.equal(capRW.data.canRebuild, true);

  const prevRW = await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sessRW.id, action: 'preview', expectedSpaceId: 'ws-rw' }, OWNER_INV);
  assert.equal(prevRW.ok, true);
  assert.equal(prevRW.data.spaceId, 'ws-rw');
  assert.equal(prevRW.data.canStart, true);

  const hitsBeforeReplay = backendHits.length;
  const replayRes = await host.callService(
    REBUILD_SERVICE_NAME,
    'rebuild',
    { sessionId: sessDefault.id, action: 'start', previewId: prevRW.data.previewId, confirmRealModel: true },
    OWNER_INV,
  );
  assert.equal(replayRes.ok, false);
  assert.equal(replayRes.status, 403);
  assert.equal(replayRes.error.code, 'CROSS_SPACE_DENIED');
  assert.equal(backendHits.length, hitsBeforeReplay, 'Cross-space previewId replay must fail before backend call');
});

test('global enableWriteTools:false cannot be weakened by per-space enableWriteTools:true', async (t) => {
  const root = mkdtempSync(join(tmpdir(), 'steno-gw-global-ro-'));
  t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 6 }));

  const sp = createExternalSpaceRow(root, 'ws-try-escalate', 38111, { enableWriteTools: true });
  const sess = { id: 'sess-esc', header: { id: 'sess-esc', cwd: sp.cwdDir, origin: 'user', delegationDepth: 0 } };
  const host = createMockHost([sess]);

  await apply(
    host.ctx,
    {
      workspaceDir: join(root, 'runtime'),
      enableMemoryPanel: false,
      enableRebuild: true,
      enableWriteTools: false,
      spaces: [sp.row],
    },
    {
      homeDir: root,
      baseDir: join(root, 'profile'),
      env: {},
      defineTool: (d) => d,
      rebuild: { protocol: makeFakeProtocol() },
      fetchImpl: async () => assert.fail('must not call backend when globally read-only'),
    },
  );
  const registry = host.provided.get('stenoMemory').registry;
  t.after(() => registry.dispose());

  assert.equal(registry.get('ws-try-escalate').enableWriteTools, false);
  const cap = await host.callService(REBUILD_SERVICE_NAME, 'capability', { sessionId: sess.id }, OWNER_INV);
  assert.equal(cap.ok, true);
  assert.equal(cap.data.writable, false);
  assert.equal(cap.data.canRebuild, false);

  const prev = await host.callService(REBUILD_SERVICE_NAME, 'rebuild', { sessionId: sess.id, action: 'preview' }, OWNER_INV);
  assert.equal(prev.ok, false);
  assert.equal(prev.status, 403);
  assert.equal(prev.error.code, 'FORBIDDEN');
});

test('mapBackendError accurately maps all direct_reextract / model-adapter codes and never returns HTTP 200 on error', async () => {
  let nextResponse = null;
  const space = {
    id: 'ws-err',
    name: 'Error Test Space',
    endpoint: 'http://127.0.0.1:38120',
    managed: false,
    enableWriteTools: true,
    readOnly: false,
    llmConfigured: true,
    revoked: false,
    paused: false,
    starting: false,
    fault: '',
    unreachable: false,
    assertAvailable() {},
    async check() {},
    client: {
      async request() {
        return nextResponse;
      },
    },
  };
  const session = { id: 'sess-err', header: { id: 'sess-err', cwd: '/tmp/ws-err', origin: 'user', delegationDepth: 0 } };
  const sessions = new Map([[session.id, session]]);
  const registry = {
    route: () => space,
    get: (id) => (id === space.id ? space : null),
  };
  const logic = createRebuildGatewayLogic({
    ctx: { sessions },
    registry,
    verifyHealth: false,
  });
  const ownerCtx = { invocation: OWNER_INV };

  const cases = [
    ['REMOTE_MODEL_DISABLED', 'REMOTE_MODEL_DISABLED', 403],
    ['MODEL_UNCONFIGURED', 'MODEL_UNCONFIGURED', 503],
    ['REAL_MODEL_DISABLED', 'REAL_MODEL_DISABLED', 503],
    ['BINDING_MISMATCH', 'BINDING_MISMATCH', 403],
    ['HOST_MODEL_UNBOUND', 'BINDING_MISMATCH', 403],
    ['HOST_MODEL_DISABLED', 'BINDING_MISMATCH', 403],
    ['INVALID_MODEL_OUTPUT', 'INVALID_MODEL_OUTPUT', 502],
    ['UNEXPECTED_TOOL_CALL', 'INVALID_MODEL_OUTPUT', 502],
    ['MODEL_TIMEOUT', 'MODEL_TIMEOUT', 504],
    ['MODEL_CANCELLED', 'MODEL_CANCELLED', 409],
    ['MODEL_CALL_FAILED', 'MODEL_CALL_FAILED', 502],
    ['MODEL_ADAPTER_ERROR', 'MODEL_CALL_FAILED', 502],
    ['QUEUE_ONLY_INCOMPLETE', 'QUEUE_ONLY_NOT_COMPLETED', 409],
    ['NO_AUTHORIZED_TURNS', 'NO_AUTHORIZED_TURNS', 409],
    ['CONCURRENT_WRITE_CONFLICT', 'CONFLICT', 409],
    ['ROLLBACK_CONFLICT_NEW_DATA', 'ROLLBACK_UNAVAILABLE', 409],
    ['PARTIAL_REBUILD_FORBIDDEN', 'INVALID_REQUEST', 400],
    ['FORBIDDEN_MODE', 'FORBIDDEN', 403],
    ['FORBIDDEN_PARAMETER', 'FORBIDDEN', 403],
    ['SPACE_MISMATCH', 'CROSS_SPACE_DENIED', 403],
    ['SOME_UNKNOWN_FUTURE_CODE', 'UNAVAILABLE', 500],
  ];

  for (const [backendCode, expectedCode, expectedStatus] of cases) {
    // ReMe HttpService returns HTTP 200 with success:false -> StenoClient produces { ok:false, status:200, metadata:{ errorCode } }
    nextResponse = {
      ok: false,
      status: 200,
      answer: `failure ${backendCode} sk-canary-secret-1234567890`,
      metadata: { ok: false, errorCode: backendCode },
      error: `HTTP 200: ${backendCode}`,
    };
    const res = await logic.rebuild(
      { sessionId: session.id, action: 'start', previewId: `prv_${backendCode}`, confirmRealModel: true },
      ownerCtx,
    );
    assert.equal(res.ok, false, `${backendCode} must fail`);
    assert.equal(res.error.code, expectedCode, `${backendCode} -> expected ${expectedCode}, got ${res.error.code}`);
    assert.equal(res.status, expectedStatus, `${backendCode} -> expected HTTP ${expectedStatus}, got ${res.status}`);
    assert.notEqual(res.status, 200, `${backendCode} must never return HTTP 200`);
    assert.equal(JSON.stringify(res).includes('sk-canary-secret-1234567890'), false, 'zero secret leakage');
  }

  // Cached remote-blocked preview must return REMOTE_MODEL_DISABLED (403) on start without hitting backend
  nextResponse = {
    ok: true,
    status: 200,
    answer: 'blocked',
    metadata: {
      ok: true,
      spaceId: space.id,
      previewId: 'prv_remote_blocked_001',
      mode: 'llm',
      realModelAllowed: false,
      willInvokeRealModel: false,
      modelErrorCode: 'REMOTE_MODEL_DISABLED',
      canStart: false,
      blockingReasons: ['REMOTE_MODEL_DISABLED: remote model blocked (sk-canary-secret-998877665544)'],
      sources: { authorizedTurns: 1, sessionFiles: 1, revokedTurns: 0 },
      protection: { protectedCount: 0 },
      impact: { existingManagedDirectCount: 0 },
    },
  };
  const prevRem = await logic.rebuild({ sessionId: session.id, action: 'preview' }, ownerCtx);
  assert.equal(prevRem.ok, true);
  assert.equal(prevRem.data.canStart, false);
  assert.equal(prevRem.data.modelErrorCode, 'REMOTE_MODEL_DISABLED');
  assert.equal(JSON.stringify(prevRem).includes('sk-canary-secret-998877665544'), false);

  nextResponse = null; // fail if backend were called
  const startRem = await logic.rebuild(
    { sessionId: session.id, action: 'start', previewId: 'prv_remote_blocked_001', confirmRealModel: true },
    ownerCtx,
  );
  assert.equal(startRem.ok, false);
  assert.equal(startRem.status, 403);
  assert.equal(startRem.error.code, 'REMOTE_MODEL_DISABLED');
});

test('SpaceRegistry -> backend.mjs forwards trusted spaceId to managed_backend.py and rejects forged/invalid spaceId', async (t) => {
  const root = mkdtempSync(join(tmpdir(), 'steno-gw-spaceid-'));
  t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 6 }));

  const spawned = [];
  const spawnImpl = (exe, args, options) => {
    const child = new EventEmitter();
    const record = { exe, args, options, child, settings: JSON.parse(args.at(-1)) };
    spawned.push(record);
    child.pid = 8100000 + spawned.length;
    child.stdout = new EventEmitter();
    child.stdin = { end: () => child.emit('exit', 0) };
    setImmediate(() => child.stdout.emit('data', Buffer.from('STENO_LISTENING\n')));
    return child;
  };
  const fetchImpl = async () => Response.json({ success: true, metadata: { health: { healthy: true } } });

  const workND = join(root, 'work-nd');
  mkdirSync(workND, { recursive: true });
  const registry = new SpaceRegistry(
    { sessions: new Map(), logger: { info() {}, warn() {}, error() {} } },
    { workspaceDir: join(root, 'runtime'), spaces: [{ id: 'ws-managed-nd', workspaceDirs: [workND] }] },
    {
      homeDir: root,
      baseDir: join(root, 'profile'),
      env: { STENO_PYTHON: process.execPath, STENO_SPACE_ID: 'untrusted-env-override' },
      spawnImpl,
      fetchImpl,
    },
  );
  t.after(() => registry.dispose());
  await registry.update();

  const launchedIds = spawned.map((item) => item.settings.spaceId).sort();
  assert.deepEqual(launchedIds, ['default', 'ws-managed-nd'], 'Managed launch settings must carry trusted SpaceRegistry spaceIds');

  // Direct startBackend rejects forged / invalid / mismatched spaceId against live SpaceRegistry
  const fakeDataDir = join(root, 'fake-space');
  mkdirSync(join(fakeDataDir, 'control'), { recursive: true });
  const tokenFile = join(fakeDataDir, 'control', 'instance-token');
  writeFileSync(tokenFile, randomBytes(32).toString('hex'));

  const baseDeps = {
    rootDir: join(root, 'runtime'),
    homeDir: root,
    env: { STENO_PYTHON: process.execPath },
    registry,
    spawnImpl: () => assert.fail('must not spawn on untrusted spaceId'),
    fetchImpl,
  };

  for (const badId of ['', '   ', '../escape', 'CON', 'bad space', 'bad/slash']) {
    await assert.rejects(
      startBackend({ id: badId, managed: true, endpoint: 'http://127.0.0.1:41990', dataDir: fakeDataDir, tokenFile }, baseDeps),
      /trusted spaceId/i,
    );
  }
  await assert.rejects(
    startBackend({ id: 'ws-managed-nd', managed: true, endpoint: 'http://127.0.0.1:41991', dataDir: fakeDataDir, tokenFile }, baseDeps),
    /SpaceRegistry binding/i,
  );
});

const LIVE_PYTHON = process.env.STENO_TEST_PYTHON || '';

test(
  'live SpaceRegistry -> backend.mjs -> managed_backend.py binds non-default spaceId end-to-end',
  { skip: !LIVE_PYTHON || !existsSync(LIVE_PYTHON) },
  async (t) => {
    const root = mkdtempSync(join(tmpdir(), 'steno-gw-live-py-'));
    let registry;
    t.after(async () => {
      await registry?.dispose();
      rmSync(root, { recursive: true, force: true, maxRetries: 8, retryDelay: 100 });
    });

    const workND = join(root, 'work-nd');
    mkdirSync(workND, { recursive: true });
    const sessND = { id: 'sess-live-nd', header: { id: 'sess-live-nd', cwd: workND, origin: 'user', delegationDepth: 0 } };
    const host = createMockHost([sessND]);

    const env = {
      ...process.env,
      STENO_PYTHON: LIVE_PYTHON,
      PYTHONPATH: REPO_ROOT,
      STENO_EMBEDDING_ENABLED: '0',
      REME_STENO_DIRECT: '1',
      REME_STENO_DIRECT_ALLOW_REMOTE_MODEL: '0',
      LLM_BACKEND: 'openai',
      LLM_MODEL_NAME: 'local-check-model',
      LLM_BASE_URL: 'http://127.0.0.1:1/v1',
      LLM_API_KEY: '',
      STENO_LLM_STREAM: '0',
    };
    for (const k of ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']) {
      delete env[k];
    }
    env.NO_PROXY = '127.0.0.1,localhost,::1';

    await apply(
      host.ctx,
      {
        workspaceDir: join(root, 'runtime'),
        enableMemoryPanel: false,
        enableRebuild: true,
        spaces: [
          {
            id: 'ws-managed-nd',
            name: 'Managed Non-Default',
            managed: true,
            workspaceDirs: [workND],
            autoMemoryEnabled: false,
          },
        ],
      },
      {
        homeDir: root,
        baseDir: join(root, 'profile'),
        env,
        defineTool: (d) => d,
        rebuild: { protocol: makeFakeProtocol() },
        // Drop `-I` in this isolated test only so PYTHONPATH loads repo/reme instead of installed site-packages.
        spawnImpl: (exe, args, opts) => spawn(exe, args.filter((a) => a !== '-I'), opts),
      },
    );
    registry = host.provided.get('stenoMemory').registry;

    const space = registry.get('ws-managed-nd');
    assert.equal(space.fault, undefined, `managed space startup fault: ${space.fault}`);
    assert.ok(space.backend?.pid, 'managed_backend.py must be running');

    // Seed one isolated verbatim turn so preview exercises real direct_reextract space check
    const dialogDir = join(space.dataDir, 'memory', 'session', 'dialog');
    mkdirSync(dialogDir, { recursive: true });
    writeFileSync(
      join(dialogDir, 'sess-live-1.jsonl'),
      JSON.stringify({
        id: 'u-1',
        role: 'user',
        content: [{ type: 'text', text: '非默认托管空间绑定校验记录。' }],
        created_at: '2026-12-27T12:00:00+08:00',
      }) + '\n',
      'utf8',
    );

    // 1. Real stenoRebuild preview through SpaceRegistry -> managed_backend.py succeeds with spaceId='ws-managed-nd'!
    const prev = await host.callService(
      REBUILD_SERVICE_NAME,
      'rebuild',
      { sessionId: sessND.id, action: 'preview', expectedSpaceId: 'ws-managed-nd' },
      OWNER_INV,
    );
    assert.equal(prev.ok, true, `Expected live managed preview to succeed, got ${JSON.stringify(prev)}`);
    assert.equal(prev.data.spaceId, 'ws-managed-nd');
    assert.equal(prev.data.summary.authorizedTurns, 1);

    // 2. Direct HTTP probe with mismatched spaceId='default' MUST be rejected by managed_backend.py with SPACE_MISMATCH!
    const token = readFileSync(space.tokenFile, 'utf8').trim();
    const mismatchResp = await fetch(`${space.endpoint}/direct_reextract`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-ReMe-API-Token': token },
      body: JSON.stringify({ action: 'preview', spaceId: 'default', mode: 'llm' }),
    });
    const mismatchJson = await mismatchResp.json();
    assert.equal(mismatchJson.success, false);
    assert.equal(mismatchJson.metadata.errorCode, 'SPACE_MISMATCH');
  },
);
