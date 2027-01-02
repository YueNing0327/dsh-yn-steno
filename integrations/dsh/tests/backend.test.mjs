import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

import {
  resolveSharedModelDir, shouldManageSharedEmbedding, startBackend, startSharedEmbedding,
} from '../plugins/dsh-steno-plugin/package/lib/backend.mjs';
import { SpaceRegistry } from '../plugins/dsh-steno-plugin/package/lib/space-registry.mjs';

function fixture(t) {
  const rootDir = mkdtempSync(join(tmpdir(), 'steno-backend-'));
  t.after(() => rmSync(rootDir, { recursive: true, force: true }));
  const calls = [];
  const deps = {
    rootDir, homeDir: rootDir, env: { STENO_PYTHON: process.execPath },
    spawnImpl(exe, args, options) {
      const child = new EventEmitter();
      const call = { exe, args, options, child, stopped: false };
      calls.push(call);
      child.pid = 9000000 + calls.length;
      child.stdout = new EventEmitter();
      child.stdin = { end() {
        if (!call.stopped) {
          call.stopped = true;
          child.emit('exit', 0);
        }
      } };
      setImmediate(() => {
        child.stdout.emit('data', Buffer.from('STENO_LIS'));
        child.stdout.emit('data', Buffer.from('TENING\r\n'));
      });
      return child;
    },
    async fetchImpl(url, request) {
      const call = calls.find(item => JSON.parse(item.args.at(-1)).port === Number(new URL(url).port));
      call.probe = request;
      return Response.json({ success: true, metadata: { health: { healthy: true } } });
    },
  };
  const make = (id, port) => {
    const dataDir = join(rootDir, 'spaces', id);
    mkdirSync(join(dataDir, 'control'), { recursive: true });
    const tokenFile = join(dataDir, 'control', 'instance-token');
    writeFileSync(tokenFile, randomBytes(32).toString('hex'));
    return { id, managed: true, tokenFile, endpoint: 'http://127.0.0.1:' + port, dataDir };
  };
  return { a: make('alpha', 41708), b: make('beta', 47568), deps, calls };
}

test('workers share only Python/model cache; use independent auth, index roots and dream cron', async t => {
  const { a, b, deps, calls } = fixture(t);
  const stale = join(a.dataDir, 'steno-managed.pid');
  writeFileSync(stale, String(process.pid));
  const handles = await Promise.all([
    startBackend(a, deps), startBackend({ ...b, autoDreamEnabled: true, dreamCron: '5 6 * * *' }, deps),
  ]);
  t.after(() => Promise.all(handles.map(handle => handle.dispose())));
  assert.equal(calls.length, 2);
  const [first, second] = calls;
  assert.equal(readFileSync(stale, 'utf8').trim(), String(handles[0].pid));
  for (const { exe, args, options, probe } of calls) {
    assert.equal(exe, process.execPath);
    assert.equal(options.windowsHide, true);
    assert.ok(args.includes('-I') && args.includes('-B'));
    assert.ok(!args.join(' ').includes(options.env.REME_API_TOKEN));
    assert.equal(probe.headers['X-ReMe-API-Token'], options.env.REME_API_TOKEN);
    assert.equal(probe.redirect, 'error');
    assert.equal(options.env.HF_HUB_OFFLINE, '1');
    assert.equal(JSON.parse(args.at(-1)).workspace, join(options.cwd, 'memory'));
  }
  assert.notEqual(first.options.cwd, second.options.cwd);
  assert.notEqual(first.options.env.REME_API_TOKEN, second.options.env.REME_API_TOKEN);
  assert.equal(first.options.env.STENO_MODEL_CACHE_DIR, second.options.env.STENO_MODEL_CACHE_DIR);
  assert.equal(JSON.parse(first.args.at(-1)).autoDreamEnabled, false);
  assert.equal(JSON.parse(second.args.at(-1)).dreamCron, '5 6 * * *');
  await handles[1].dispose();
  assert.throws(() => handles[1].assertRunning(), /not running/);
  handles[0].assertRunning();
  assert.equal(first.stopped, false);
  assert.equal(existsSync(join(b.dataDir, 'steno-managed.pid')), false);
});

test('refuses unmanaged or non-loopback startup before invoking Python', async t => {
  const { a, deps, calls } = fixture(t);
  await assert.rejects(startBackend({ ...a, managed: false }, deps), /loopback/);
  await assert.rejects(startBackend({ ...a, endpoint: 'http://0.0.0.0:41888' }, deps), /loopback/);
  await assert.rejects(startBackend(a, { ...deps, env: { STENO_PYTHON: 'not-absolute' } }), /absolute/);
  assert.equal(calls.length, 0);
});

test('auth failure, unhealthy response and cancelled startup reap only the owned child', async t => {
  const { a, deps, calls } = fixture(t);
  deps.fetchImpl = async () => new Response('invalid', { status: 401 });
  await assert.rejects(startBackend(a, deps), /401/);
  deps.fetchImpl = async () => Response.json({ success: true, metadata: { health: { healthy: false } } });
  await assert.rejects(startBackend(a, deps), /Unhealthy/);
  const controller = new AbortController();
  deps.fetchImpl = async () => {
    controller.abort(new Error('host stopping'));
    throw new Error('network unavailable');
  };
  await assert.rejects(startBackend(a, { ...deps, signal: controller.signal }), /host stopping/);
  assert.equal(calls.length, 3);
  assert.ok(calls.every(call => call.stopped));
  assert.equal(existsSync(join(a.dataDir, 'steno-managed.pid')), false);
});

test('3.5.4 managed backend defaults STENO_35_GA_ENABLED=1, v2_RF read-side switches, and respects explicit overrides', async t => {
  const { a, b, deps, calls } = fixture(t);
  const hDefault = await startBackend(a, deps);
  t.after(() => hDefault.dispose());
  const envDefault = calls[0].options.env;
  assert.equal(envDefault.REME_STENO_V3, '1');
  assert.equal(envDefault.REME_STENO_V3_R4, '1');
  assert.equal(envDefault.REME_STENO_DIRECT, '1');
  assert.equal(envDefault.STENO_35_GA_ENABLED, '1');
  assert.equal(envDefault.STENO_REEXTRACT_JOINT_06B, '1');
  assert.equal(envDefault.STENO_351_L2_ISOLATE_UNRANKED_NOTES, '1');
  assert.equal(envDefault.STENO_351_L2_TAIL_MODE, 'hc_mmr');
  assert.equal(envDefault.STENO_354_ENABLED, '1');
  assert.equal(envDefault.STENO_351_TAIL_MMR_LAMBDA, '0.78');
  assert.equal(envDefault.STENO_351_ASSISTANT_GUARD, 'residual');
  assert.equal(envDefault.STENO_353_LAST1_UNSIGNED_FIX, '1');
  assert.equal(envDefault.STENO_353_NARROW_ENV, '1');
  assert.equal(envDefault.STENO_353_REUSE_BM25, '1');
  assert.equal(envDefault.STENO_353_DRAFT_BPE, '1');
  assert.equal(envDefault.STENO_353_DUE_PREFILTER, '1');
  assert.equal(envDefault.STENO_LIVE_BATCH_SIZE, '4');
  assert.equal(envDefault.STENO_353_CALENDAR_BIND, undefined);

  const hOverride = await startBackend(b, {
    ...deps,
    env: {
      ...deps.env,
      STENO_354_ENABLED: '0',
      STENO_35_GA_ENABLED: '0',
      STENO_REEXTRACT_JOINT_06B: '0',
      REME_STENO_DIRECT: '0',
      STENO_351_L2_ISOLATE_UNRANKED_NOTES: '0',
      STENO_351_L2_TAIL_MODE: 'off',
      STENO_351_ASSISTANT_GUARD: 'off',
      STENO_353_LAST1_UNSIGNED_FIX: '0',
      STENO_353_NARROW_ENV: '0',
      STENO_353_REUSE_BM25: '0',
      STENO_353_DRAFT_BPE: '0',
      STENO_353_DUE_PREFILTER: '0',
      STENO_LIVE_BATCH_SIZE: '1',
    },
  });
  t.after(() => hOverride.dispose());
  const envOverride = calls[1].options.env;
  assert.equal(envOverride.STENO_354_ENABLED, '0');
  assert.equal(envOverride.STENO_351_TAIL_MMR_LAMBDA, '0.50');
  assert.equal(envOverride.STENO_35_GA_ENABLED, '0');
  assert.equal(envOverride.STENO_REEXTRACT_JOINT_06B, '0');
  assert.equal(envOverride.REME_STENO_DIRECT, '0');
  assert.equal(envOverride.STENO_351_L2_ISOLATE_UNRANKED_NOTES, '0');
  assert.equal(envOverride.STENO_351_L2_TAIL_MODE, 'off');
  assert.equal(envOverride.STENO_351_ASSISTANT_GUARD, 'off');
  assert.equal(envOverride.STENO_353_LAST1_UNSIGNED_FIX, '0');
  assert.equal(envOverride.STENO_353_NARROW_ENV, '0');
  assert.equal(envOverride.STENO_353_REUSE_BM25, '0');
  assert.equal(envOverride.STENO_353_DRAFT_BPE, '0');
  assert.equal(envOverride.STENO_353_DUE_PREFILTER, '0');
  assert.equal(envOverride.STENO_LIVE_BATCH_SIZE, '1');
});

test('native shared 0.6B service lifecycle, unified cache modelDir, token hygiene, and SpaceRegistry multi-space wiring', async t => {
  const rootDir = mkdtempSync(join(tmpdir(), 'steno-shared-emb-'));
  t.after(() => rmSync(rootDir, { recursive: true, force: true }));

  // Unified cache path resolution prefers STENO_MODEL_CACHE_DIR/steno-qwen3-embedding-0.6b-v2-mrl
  const cacheDir = join(rootDir, 'cache');
  const unifiedModelDir = join(cacheDir, 'steno-qwen3-embedding-0.6b-v2-mrl');
  mkdirSync(unifiedModelDir, { recursive: true });
  writeFileSync(join(unifiedModelDir, 'config.json'), '{}');
  writeFileSync(join(unifiedModelDir, 'model.safetensors'), 'stub');
  assert.equal(resolveSharedModelDir({ STENO_MODEL_CACHE_DIR: cacheDir }, rootDir), unifiedModelDir);

  // Activation policy: 2+ managed spaces auto-enable; single space or external openai disables
  assert.equal(shouldManageSharedEmbedding([{ id: 'a', managed: true }], {}), false);
  assert.equal(shouldManageSharedEmbedding([{ id: 'a', managed: true }, { id: 'b', managed: true }], {}), true);
  assert.equal(
    shouldManageSharedEmbedding([{ id: 'a', managed: true }, { id: 'b', managed: true }], { EMBEDDING_BACKEND: 'openai' }),
    false,
  );
  assert.equal(
    shouldManageSharedEmbedding([{ id: 'a', managed: true }, { id: 'b', managed: true }], { STENO_SHARED_EMBEDDING_MANAGED: '0' }),
    false,
  );
  assert.equal(
    shouldManageSharedEmbedding([{ id: 'a', managed: true }], { STENO_SHARED_EMBEDDING_MANAGED: '1' }),
    true,
  );

  // Rejects forbidden legacy 4B port 18883
  await assert.rejects(
    startSharedEmbedding({
      rootDir, homeDir: rootDir,
      env: { STENO_PYTHON: process.execPath, STENO_SHARED_EMBEDDING_PORT: '18883' },
    }),
    /Invalid STENO_SHARED_EMBEDDING_PORT/,
  );

  // End-to-end SpaceRegistry multi-space test: spawns 1 shared 0.6B service + 2 space workers
  const spawned = [];
  const spawnImpl = (exe, args, options) => {
    const child = new EventEmitter();
    const call = { exe, args, options, child, stopped: false };
    spawned.push(call);
    child.pid = 9100000 + spawned.length;
    child.stdout = new EventEmitter();
    child.stdin = {
      end() {
        if (!call.stopped) {
          call.stopped = true;
          child.emit('exit', 0);
        }
      },
    };
    setImmediate(() => {
      if (args.includes('reme.direct.shared_embedding.server')) {
        child.stdout.emit('data', Buffer.from('STENO_SHARED_EMBEDDING_LISTENING 18922\n'));
      } else {
        child.stdout.emit('data', Buffer.from('STENO_LISTENING\r\n'));
      }
    });
    return child;
  };
  const healthTokens = [];
  const fetchImpl = async (url, req) => {
    if (url.endsWith('/health')) {
      healthTokens.push(req.headers['X-Steno-Embedding-Token']);
      return Response.json({ ok: true, engine_loaded: true, dimensions: 1024 });
    }
    return Response.json({ success: true, metadata: { health: { healthy: true } } });
  };

  const registry = new SpaceRegistry(
    { logger: { info() {}, warn() {}, error() {} } },
    { workspaceDir: rootDir, spaces: [{ id: 'default' }, { id: 'science' }] },
    {
      rootDir, homeDir: rootDir,
      env: { STENO_PYTHON: process.execPath, STENO_MODEL_CACHE_DIR: cacheDir },
      spawnImpl, fetchImpl,
    },
  );
  await registry.update();

  assert.equal(spawned.length, 3, 'Expected 1 shared 0.6B server + 2 managed space workers');
  const sharedCall = spawned[0];
  assert.ok(sharedCall.args.includes('reme.direct.shared_embedding.server'));
  assert.ok(sharedCall.args.includes('--exit-on-stdin-eof'));
  assert.ok(sharedCall.args.includes('--model-dir'));
  assert.equal(sharedCall.args[sharedCall.args.indexOf('--model-dir') + 1], unifiedModelDir);
  assert.equal(sharedCall.args[sharedCall.args.indexOf('--allowed-spaces') + 1], 'default,science');
  const tokenFile = sharedCall.args[sharedCall.args.indexOf('--token-file') + 1];
  const tokenValue = readFileSync(tokenFile, 'utf8').trim();
  assert.ok(tokenValue.length >= 64);
  assert.equal(healthTokens[0], tokenValue);
  assert.ok(!sharedCall.args.join(' ').includes(tokenValue), 'Token must never appear in CLI args');
  assert.equal(existsSync(join(rootDir, 'control', 'shared-embedding.pid')), true);

  for (const workerCall of spawned.slice(1)) {
    assert.equal(workerCall.options.env.EMBEDDING_BACKEND, 'shared_embedding');
    assert.equal(workerCall.options.env.STENO_SHARED_EMBEDDING_URL, 'http://127.0.0.1:18922');
    assert.equal(workerCall.options.env.STENO_SHARED_EMBEDDING_TOKEN_FILE, tokenFile);
    assert.equal(workerCall.options.env.STENO_35_GA_ENABLED, '1');
    assert.equal(workerCall.options.env.STENO_REEXTRACT_JOINT_06B, '1');
  }

  await registry.dispose();
  assert.ok(spawned.every(call => call.stopped), 'Dispose must stop both space workers and shared 0.6B server');
  assert.equal(existsSync(join(rootDir, 'control', 'shared-embedding.pid')), false);
});

test('multi-space auto shared embedding falls back when local 0.6B weights are absent, while explicit mode fails closed', async t => {
  const rootDir = mkdtempSync(join(tmpdir(), 'steno-shared-fallback-'));
  t.after(() => rmSync(rootDir, { recursive: true, force: true }));

  const spawned = [];
  const spawnImpl = (exe, args, options) => {
    const child = new EventEmitter();
    const call = { exe, args, options, child, settings: JSON.parse(args.at(-1)) };
    spawned.push(call);
    child.pid = 9200000 + spawned.length;
    child.stdout = new EventEmitter();
    child.stdin = { end: () => child.emit('exit', 0) };
    setImmediate(() => child.stdout.emit('data', Buffer.from('STENO_LISTENING\r\n')));
    return child;
  };
  const fetchImpl = async () => Response.json({ success: true, metadata: { health: { healthy: true } } });

  // Auto mode (2 managed spaces, no weights cached): falls back cleanly to per-space workers
  const autoRegistry = new SpaceRegistry(
    { logger: { info() {}, warn() {}, error() {} } },
    { workspaceDir: join(rootDir, 'auto'), spaces: [{ id: 'default' }, { id: 'science' }] },
    { homeDir: rootDir, env: { STENO_PYTHON: process.execPath }, spawnImpl, fetchImpl },
  );
  t.after(() => autoRegistry.dispose());
  await autoRegistry.update();
  assert.deepEqual(spawned.map(call => call.settings.spaceId).sort(), ['default', 'science']);
  assert.equal(autoRegistry.get('default').fault, undefined);
  assert.equal(autoRegistry.get('science').fault, undefined);

  // Explicit mode (STENO_SHARED_EMBEDDING_MANAGED=1, no weights cached): fails closed without spawning workers
  const explicitSpawned = [];
  const explicitRegistry = new SpaceRegistry(
    { logger: { info() {}, warn() {}, error() {} } },
    { workspaceDir: join(rootDir, 'explicit'), spaces: [{ id: 'default' }, { id: 'science' }] },
    {
      homeDir: rootDir,
      env: { STENO_PYTHON: process.execPath, STENO_SHARED_EMBEDDING_MANAGED: '1' },
      spawnImpl: (...args) => { explicitSpawned.push(args); return spawnImpl(...args); },
      fetchImpl,
    },
  );
  t.after(() => explicitRegistry.dispose());
  await explicitRegistry.update();
  assert.equal(explicitSpawned.length, 0);
  assert.match(explicitRegistry.get('default').fault, /Shared embedding unavailable/i);
  assert.match(explicitRegistry.get('science').fault, /Shared embedding unavailable/i);
});
