import { spawn, spawnSync } from 'node:child_process';
import { createHash, randomBytes, randomUUID } from 'node:crypto';
import {
  closeSync, existsSync, lstatSync, mkdirSync, openSync, readdirSync, readFileSync, renameSync, unlinkSync, writeFileSync,
} from 'node:fs';
import { createServer } from 'node:net';
import { isAbsolute, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { verifyToken } from './space-plan.mjs';
import { createHostModel } from './host-model-bridge.mjs';

const packageDir = fileURLToPath(new URL('../../../../', import.meta.url));
const worker = fileURLToPath(new URL('managed_backend.py', import.meta.url));
const windows = process.platform === 'win32';
const preparing = new Map();
const SAFE_SPACE_ID_PATTERN = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
const RESERVED_SPACE_ID_PATTERN = /^(?:con|prn|aux|nul|com\d|lpt\d)$/i;
const DEFAULT_SHARED_EMBEDDING_PORT = 18906;
const FORBIDDEN_SHARED_EMBEDDING_PORT = 18883;
const SHARED_MODEL_SUBDIR = 'steno-qwen3-embedding-0.6b-v2-mrl';

function resolveTrustedSpaceId(space, registry) {
  const rawId = typeof space?.id === 'string' ? space.id : '';
  if (!SAFE_SPACE_ID_PATTERN.test(rawId) || RESERVED_SPACE_ID_PATTERN.test(rawId)) {
    throw new Error('Managed backend requires a valid trusted spaceId');
  }
  if (registry && typeof registry.get === 'function') {
    let registered;
    try {
      registered = registry.get(rawId);
    } catch {
      registered = null;
    }
    if (registered !== space || registered?.id !== rawId) {
      throw new Error('Managed backend spaceId must match the live SpaceRegistry binding');
    }
  }
  return rawId;
}

function privatePath(file, directory = false) {
  const info = lstatSync(file, { throwIfNoEntry: false });
  if (info && !(directory ? info.isDirectory() : info.isFile() && info.nlink === 1)) {
    throw new Error(`Invalid or redirected managed path: ${file}`);
  }
  return file;
}

function launch(executable, args, cwd, env, logFile, spawnImpl, bootstrap = false) {
  const log = openSync(privatePath(logFile), 'a', 0o600);
  let child;
  try {
    child = spawnImpl(executable, args, {
      cwd, env, windowsHide: true, detached: !windows,
      stdio: bootstrap ? ['ignore', log, log] : ['pipe', 'pipe', log],
    });
  } finally {
    closeSync(log);
  }
  let stopped = false;
  const exited = new Promise((resolve) => {
    const finish = (code) => {
      stopped = true;
      // On Windows the venv launcher can exit before its Python child.
      child.stdin?.end();
      resolve(code);
    };
    child.once('error', (error) => finish(error.code || 'spawn error'));
    child.once('exit', (code, signal) => finish(code ?? signal));
  });
  function assertRunning() {
    if (stopped || !child.pid) throw new Error(`Backend not running; see ${logFile}`);
  }
  async function stop() {
    // The pipe doubles as a parent-death signal. Never kill by saved PID or by port.
    child.stdin?.end();
    const timer = setTimeout(() => {
      if (stopped || !child.pid) return;
      if (windows) {
        const result = spawnSync('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], {
          stdio: 'ignore', windowsHide: true,
        });
        if (result.status !== 0) child.kill();
      } else {
        try { process.kill(-child.pid, 'SIGKILL'); } catch { child.kill('SIGKILL'); }
      }
    }, bootstrap ? 0 : 10000);
    try {
      await exited;
    } finally {
      clearTimeout(timer);
    }
  }
  return { child, assertRunning, exited, stop };
}

async function bootstrapRuntime(rootDir, env, spawnImpl, signal) {
  const wheelDir = join(packageDir, 'vendor', 'wheels');
  const wheel = existsSync(wheelDir) && readdirSync(wheelDir).sort().reverse().find(name => /^reme_ai-.*\.whl$/.test(name));
  if (!wheel) throw new Error('Missing bundled Steno wheel. Install the complete plugin or set STENO_PYTHON.');
  const script = fileURLToPath(new URL('managed_runtime.py', import.meta.url));
  const local = (!env.EMBEDDING_BACKEND || env.EMBEDDING_BACKEND === 'local_hf' || env.EMBEDDING_BACKEND === 'shared_embedding')
    && !/^(0|no|false|off)$/i.test(env.STENO_EMBEDDING_ENABLED);
  const signature = createHash('sha256').update(readFileSync(join(wheelDir, wheel)))
    .update(JSON.stringify(local ? [env.STENO_MODEL_CACHE_DIR, env.STENO_LOCAL_EMBEDDING_MODEL] : [])).digest('hex');
  mkdirSync(rootDir, { recursive: true });
  const marker = privatePath(join(rootDir, '.steno-runtime'));
  privatePath(join(rootDir, '.steno-install.lock'));
  const venv = privatePath(join(rootDir, '.venv'), true);
  if (existsSync(venv) && !existsSync(marker)) {
    throw new Error('Existing .venv is not a Steno runtime; set STENO_PYTHON or select a different runtime root');
  }
  const python = join(rootDir, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
  if (existsSync(python) && existsSync(marker) && readFileSync(marker, 'utf8') === signature) return python;

  const args = ['-I', '-B', '-X', 'utf8', script, join(wheelDir, wheel), signature, local ? '1' : '0'];
  const candidates = windows ? ['py.exe', 'python.exe'] : ['python3', 'python'];
  const embedded = [
    process.resourcesPath && join(process.resourcesPath, 'runtime', 'primary-runtime'),
    env.DSH_INSTALL_DIR && join(env.DSH_INSTALL_DIR, 'resources', 'runtime', 'primary-runtime'),
    env.LOCALAPPDATA && join(env.LOCALAPPDATA, 'dsh-runtimes', 'dsh-primary-runtime'),
  ];
  for (const dir of embedded.filter(Boolean)) {
    const exe = join(dir, 'dependencies', 'python', windows ? 'python.exe' : 'bin/python3');
    if (existsSync(exe)) candidates.unshift(exe);
  }
  const log = join(rootDir, 'steno-bootstrap.log');
  for (const executable of candidates) {
    signal?.throwIfAborted();
    const command = executable === 'py.exe' ? ['-3', ...args] : args;
    const setup = launch(executable, command, rootDir, env, log, spawnImpl, true);
    const cancel = () => { void setup.stop(); };
    signal?.addEventListener('abort', cancel, { once: true });
    try {
      const code = await setup.exited;
      signal?.throwIfAborted();
      if (code === 'ENOENT' || code === 78) continue;
      if (code !== 0 || !existsSync(python)) throw new Error(`Steno runtime setup failed (${code}); see ${log}`);
      return python;
    } finally {
      signal?.removeEventListener('abort', cancel);
    }
  }
  throw new Error('Steno requires Python 3.11+ with venv; install Python or set STENO_PYTHON');
}

function resolvePython(rootDir, env, spawnImpl, signal) {
  if (env.STENO_PYTHON) {
    if (!isAbsolute(env.STENO_PYTHON) || !existsSync(env.STENO_PYTHON)) {
      throw new Error('STENO_PYTHON must be an existing absolute Python executable');
    }
    return env.STENO_PYTHON;
  }
  // A manually bootstrapped legacy venv remains user-owned.
  const bin = join(rootDir, '.venv', windows ? 'Scripts' : 'bin');
  const python = join(bin, windows ? 'python.exe' : 'python');
  if (!existsSync(join(rootDir, '.steno-runtime')) && existsSync(python) && existsSync(join(bin, windows ? 'reme.exe' : 'reme'))) {
    return python;
  }
  if (!preparing.has(rootDir)) {
    preparing.set(rootDir, bootstrapRuntime(rootDir, env, spawnImpl, signal).finally(() => preparing.delete(rootDir)));
  }
  return preparing.get(rootDir);
}

async function waitReady(processHandle, space, token, fetchImpl, signal) {
  signal.throwIfAborted();
  let buffer = '';
  const listening = new Promise(resolve => {
    processHandle.child.stdout.on('data', chunk => {
      buffer = (buffer + chunk).slice(-4096);
      if (/(^|\n)STENO_LISTENING\r?\n/.test(buffer)) resolve();
    });
  });
  const aborted = new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  });
  await Promise.race([listening, aborted]);
  for (;;) {
    signal.throwIfAborted();
    let response;
    try {
      response = await fetchImpl(`${space.endpoint}/health_check`, {
        method: 'POST', redirect: 'error', signal, body: '{}',
        headers: { 'Content-Type': 'application/json', 'X-ReMe-API-Token': token },
      });
    } catch {
      // Uvicorn starts listening only after Application.start() recovers the index.
      await delay(150, undefined, { signal });
      continue;
    }
    if (!response.ok) throw new Error(`Backend health_check HTTP ${response.status}`);
    const body = await response.json();
    if (!body.success || !body.metadata?.health?.healthy) throw new Error('Unhealthy Steno backend');
    return;
  }
}

function recordPid(file, pid) {
  // The authenticated child now holds managed.lock. An interrupted host may
  // have left an old launcher number here; the diagnostic never owns a process.
  if (existsSync(file)) {
    const previous = lstatSync(file);
    if (!previous.isFile() || previous.nlink !== 1 || previous.size > 32 || !/^\d+$/.test(readFileSync(file, 'utf8').trim())) {
      throw new Error('Refusing to overwrite an unexpected managed PID file');
    }
  }
  const temp = file + '.' + randomUUID();
  writeFileSync(temp, `${pid}\n`, { flag: 'wx', mode: 0o600 });
  try {
    renameSync(temp, file);
  } finally {
    if (existsSync(temp)) unlinkSync(temp);
  }
}

function hasModelWeights(dir) {
  return Boolean(dir && existsSync(join(dir, 'config.json')) && existsSync(join(dir, 'model.safetensors')));
}

export function resolveSharedModelDir(sharedEnv, homeDir) {
  const explicit = sharedEnv.STENO_SHARED_EMBEDDING_MODEL_DIR?.trim();
  if (explicit) return explicit;
  const cacheDir = sharedEnv.STENO_MODEL_CACHE_DIR?.trim() || join(homeDir, '.cache', 'steno', 'models');
  const candidates = [
    join(cacheDir, SHARED_MODEL_SUBDIR),
    cacheDir,
    join(homeDir, '.cache', 'steno', 'models', SHARED_MODEL_SUBDIR),
    join(homeDir, '.steno', 'models', 'qwen3-0.6b-v2-mt-mrl'),
  ];
  for (const cand of candidates) {
    if (hasModelWeights(cand)) return cand;
  }
  return join(cacheDir, SHARED_MODEL_SUBDIR);
}

export function isSharedEmbeddingExplicit(env = process.env) {
  if (/^(0|no|false|off)$/i.test(String(env.STENO_EMBEDDING_ENABLED ?? '').trim())) return false;
  if (/^(0|no|false|off)$/i.test(String(env.STENO_SHARED_EMBEDDING_MANAGED ?? '').trim())) return false;
  if (env.STENO_SHARED_EMBEDDING_URL?.trim()) return false;
  if (/^(1|yes|true|on)$/i.test(String(env.STENO_SHARED_EMBEDDING_MANAGED ?? '').trim())) return true;
  return String(env.EMBEDDING_BACKEND ?? '').trim() === 'shared_embedding';
}

export function shouldManageSharedEmbedding(managedSpaces, env = process.env) {
  if (!Array.isArray(managedSpaces) || managedSpaces.length === 0) return false;
  if (/^(0|no|false|off)$/i.test(String(env.STENO_EMBEDDING_ENABLED ?? '').trim())) return false;
  if (/^(0|no|false|off)$/i.test(String(env.STENO_SHARED_EMBEDDING_MANAGED ?? '').trim())) return false;
  if (env.STENO_SHARED_EMBEDDING_URL?.trim()) return false;
  const backend = String(env.EMBEDDING_BACKEND ?? '').trim();
  if (backend && backend !== 'local_hf' && backend !== 'shared_embedding') return false;
  if (isSharedEmbeddingExplicit(env)) return true;
  return managedSpaces.length >= 2;
}

function ensureSharedEmbeddingToken(controlDir) {
  const tokenFile = privatePath(join(controlDir, 'shared-embedding.token'));
  if (existsSync(tokenFile)) {
    const token = readFileSync(tokenFile, 'utf8').trim();
    if (token.length < 32 || /[\r\n]/.test(token)) {
      throw new Error('Managed shared embedding requires a valid >=32-char token file');
    }
    return { tokenFile, token };
  }
  const token = randomBytes(32).toString('hex');
  const temp = tokenFile + '.' + randomUUID();
  writeFileSync(temp, `${token}\n`, { flag: 'wx', mode: 0o600 });
  try {
    renameSync(temp, tokenFile);
  } finally {
    if (existsSync(temp)) unlinkSync(temp);
  }
  return { tokenFile, token };
}

async function isLoopbackPortFree(port) {
  return new Promise((resolve) => {
    const srv = createServer();
    srv.unref();
    srv.once('error', () => resolve(false));
    srv.listen(port, '127.0.0.1', () => {
      srv.close(() => resolve(true));
    });
  });
}

async function pickSharedEmbeddingPort(env) {
  const raw = env.STENO_SHARED_EMBEDDING_PORT?.trim();
  if (raw) {
    const parsed = Number(raw);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535 || parsed === FORBIDDEN_SHARED_EMBEDDING_PORT) {
      throw new Error(`Invalid STENO_SHARED_EMBEDDING_PORT: ${raw}`);
    }
    return parsed;
  }
  return (await isLoopbackPortFree(DEFAULT_SHARED_EMBEDDING_PORT)) ? DEFAULT_SHARED_EMBEDDING_PORT : 0;
}

async function waitSharedEmbeddingReady(processHandle, token, fetchImpl, signal) {
  signal.throwIfAborted();
  let buffer = '';
  const listening = new Promise((resolve, reject) => {
    processHandle.child.stdout.on('data', chunk => {
      buffer = (buffer + chunk).slice(-4096);
      const match = /(?:^|\n)STENO_SHARED_EMBEDDING_LISTENING (\d+)\r?\n/.exec(buffer);
      if (match) {
        const boundPort = Number(match[1]);
        if (!Number.isInteger(boundPort) || boundPort < 1 || boundPort > 65535 || boundPort === FORBIDDEN_SHARED_EMBEDDING_PORT) {
          reject(new Error(`Invalid shared embedding bound port: ${match[1]}`));
        } else {
          resolve(boundPort);
        }
      }
    });
  });
  const aborted = new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  });
  const boundPort = await Promise.race([listening, aborted]);
  const endpoint = `http://127.0.0.1:${boundPort}`;
  for (;;) {
    signal.throwIfAborted();
    let response;
    try {
      response = await fetchImpl(`${endpoint}/health`, {
        method: 'GET', redirect: 'error', signal,
        headers: { 'X-Steno-Embedding-Token': token },
      });
    } catch {
      await delay(150, undefined, { signal });
      continue;
    }
    if (!response.ok) throw new Error(`Shared embedding health HTTP ${response.status}`);
    const body = await response.json();
    if (!body.ok || !body.engine_loaded || body.dimensions !== 1024) {
      await delay(150, undefined, { signal });
      continue;
    }
    return { port: boundPort, endpoint };
  }
}

/** Start one host-owned loopback shared 0.6B embedding service for multi-space Steno deployments. */
export async function startSharedEmbedding({
  rootDir, homeDir, env = process.env, allowedSpaces = [], logger, signal, spawnImpl = spawn, fetchImpl = globalThis.fetch,
}) {
  signal?.throwIfAborted();
  const normalizedSpaces = [...new Set(
    (allowedSpaces || []).map(id => String(id || '').trim()).filter(Boolean),
  )].sort();
  for (const id of normalizedSpaces) {
    if (!SAFE_SPACE_ID_PATTERN.test(id) || RESERVED_SPACE_ID_PATTERN.test(id)) {
      throw new Error(`Invalid spaceId for shared embedding allowlist: ${id}`);
    }
  }
  const shared = {
    ...env,
    STENO_MODEL_CACHE_DIR: env.STENO_MODEL_CACHE_DIR || join(homeDir, '.cache', 'steno', 'models'),
    PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1',
  };
  const python = await resolvePython(rootDir, shared, spawnImpl, signal);
  signal?.throwIfAborted();
  const requestedPort = await pickSharedEmbeddingPort(env);
  const modelDir = resolveSharedModelDir(shared, homeDir);
  if (!hasModelWeights(modelDir)) {
    throw new Error(`Missing local shared embedding model weights in ${modelDir}`);
  }
  const control = privatePath(join(rootDir, 'control'), true);
  mkdirSync(control, { recursive: true });
  const { tokenFile, token } = ensureSharedEmbeddingToken(control);
  const log = join(control, 'shared-embedding.log');
  const childEnv = {
    ...shared,
    HF_HOME: shared.STENO_MODEL_CACHE_DIR, HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1',
    NO_PROXY: [env.NO_PROXY, 'localhost,127.0.0.1,::1'].filter(Boolean).join(','),
  };
  const args = [
    '-I', '-B', '-X', 'utf8',
    '-m', 'reme.direct.shared_embedding.server',
    '--host', '127.0.0.1',
    '--port', String(requestedPort),
    '--token-file', tokenFile,
    '--model-dir', modelDir,
    '--exit-on-stdin-eof',
  ];
  if (normalizedSpaces.length > 0) {
    args.push('--allowed-spaces', normalizedSpaces.join(','));
  }
  const handle = launch(python, args, rootDir, childEnv, log, spawnImpl);
  const pid = handle.child.pid;
  const pidFile = join(control, 'shared-embedding.pid');
  const lifetime = new AbortController();
  let ownsPidFile = false;
  handle.exited.then(code => {
    lifetime.abort(new Error(`Shared embedding exited (${code}); see ${log}`));
    try {
      if (ownsPidFile && readFileSync(pidFile, 'utf8').trim() === String(pid)) unlinkSync(pidFile);
    } catch { /* Diagnostic PID file only. */ }
  });
  const signals = [lifetime.signal, AbortSignal.timeout(180000)];
  if (signal) signals.push(signal);
  try {
    const { port, endpoint } = await waitSharedEmbeddingReady(handle, token, fetchImpl, AbortSignal.any(signals));
    handle.assertRunning();
    recordPid(pidFile, pid);
    ownsPidFile = true;
    logger?.info?.(`Steno shared 0.6B embedding ready (pid=${pid}, endpoint=${endpoint})`);
    return {
      pid, port, endpoint, tokenFile, modelDir,
      allowedSpaces: normalizedSpaces,
      dispose: handle.stop,
      assertRunning: handle.assertRunning,
    };
  } catch (error) {
    await handle.stop();
    throw error.name === 'AbortError' && error.cause ? error.cause : error;
  }
}

/** Only an explicitly managed space can own this handle. External endpoints are never adopted. */
export async function startBackend(space, {
  rootDir, homeDir, env = process.env, logger, signal, ctx, registry, sharedEmbedding, spawnImpl = spawn, fetchImpl = globalThis.fetch,
}) {
  const endpoint = new URL(space.endpoint);
  if (!space.managed || endpoint.protocol !== 'http:' || endpoint.hostname !== '127.0.0.1'
      || endpoint.origin !== space.endpoint || !endpoint.port) {
    throw new Error('Managed backend requires a loopback HTTP endpoint with a port');
  }
  const spaceId = resolveTrustedSpaceId(space, registry);
  signal?.throwIfAborted();
  const shared = {
    ...env,
    STENO_MODEL_CACHE_DIR: env.STENO_MODEL_CACHE_DIR || join(homeDir, '.cache', 'steno', 'models'),
    PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', PYTHONDONTWRITEBYTECODE: '1',
  };
  const python = await resolvePython(rootDir, shared, spawnImpl, signal);
  signal?.throwIfAborted();
  const token = space.tokenDigest ? verifyToken(space) : readFileSync(privatePath(space.tokenFile), 'utf8').trim();
  if (token.length < 32 || /[\r\n]/.test(token)) throw new Error('Managed backend requires a valid instance token');
  const settings = {
    spaceId,
    workspace: space.legacy ? space.dataDir : join(space.dataDir, 'memory'),
    port: Number(endpoint.port),
    autoDreamEnabled: space.autoDreamEnabled === true,
    dreamCron: space.dreamCron || '0 23 * * *',
    llmConfigured: Boolean(env.LLM_API_KEY?.trim() || env.LLM_BASE_URL?.trim() || env.LLM_BACKEND === 'ollama'),
  };
  const use354 = (env.STENO_354_ENABLED ?? '1') === '1' && (env.STENO_35_GA_ENABLED ?? '1') === '1';
  const childEnv = {
    ...shared,
    STENO_354_ENABLED: env.STENO_354_ENABLED ?? '1',
    REME_API_TOKEN: token, REME_DESKTOP_HOME: space.dataDir,
    REME_STENO_V3: env.REME_STENO_V3 ?? '1', REME_STENO_V3_R4: env.REME_STENO_V3_R4 ?? '1',
    REME_STENO_DIRECT: env.REME_STENO_DIRECT ?? '1',
    STENO_35_GA_ENABLED: env.STENO_35_GA_ENABLED ?? '1',
    STENO_REEXTRACT_JOINT_06B: env.STENO_REEXTRACT_JOINT_06B ?? '1',
    STENO_DUE_INDEX_ENABLED: env.STENO_DUE_INDEX_ENABLED ?? '1',
    STENO_351_L2_ISOLATE_UNRANKED_NOTES: env.STENO_351_L2_ISOLATE_UNRANKED_NOTES ?? '1',
    STENO_351_L2_TAIL_MODE: env.STENO_351_L2_TAIL_MODE ?? 'hc_mmr',
    STENO_351_TAIL_MMR_LAMBDA: env.STENO_351_TAIL_MMR_LAMBDA ?? (use354 ? '0.78' : '0.50'),
    STENO_351_ASSISTANT_GUARD: env.STENO_351_ASSISTANT_GUARD ?? 'residual',
    STENO_353_LAST1_UNSIGNED_FIX: env.STENO_353_LAST1_UNSIGNED_FIX ?? '1',
    STENO_353_NARROW_ENV: env.STENO_353_NARROW_ENV ?? '1',
    STENO_353_REUSE_BM25: env.STENO_353_REUSE_BM25 ?? '1',
    STENO_353_DRAFT_BPE: env.STENO_353_DRAFT_BPE ?? '1',
    STENO_353_DUE_PREFILTER: env.STENO_353_DUE_PREFILTER ?? '1',
    STENO_LIVE_BATCH_SIZE: env.STENO_LIVE_BATCH_SIZE ?? '4',
    HF_HOME: shared.STENO_MODEL_CACHE_DIR, HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1',
    NO_PROXY: [env.NO_PROXY, 'localhost,127.0.0.1,::1'].filter(Boolean).join(','),
  };
  if (sharedEmbedding?.endpoint && sharedEmbedding?.tokenFile) {
    childEnv.EMBEDDING_BACKEND = 'shared_embedding';
    childEnv.STENO_SHARED_EMBEDDING_URL = sharedEmbedding.endpoint;
    childEnv.STENO_SHARED_EMBEDDING_TOKEN_FILE = sharedEmbedding.tokenFile;
  }
  const control = privatePath(join(space.dataDir, 'control'), true);
  mkdirSync(control, { recursive: true });
  const log = join(control, 'backend.log');
  privatePath(join(control, 'managed.lock'));
  privatePath(settings.workspace, true);
  for (const name of ['daily', 'digest', 'metadata', 'session', 'mem_session', 'resource']) {
    privatePath(join(settings.workspace, name), true);
  }
  const hostModel = settings.llmConfigured ? undefined : createHostModel(ctx, space);
  if (hostModel) {
    // The worker has no account, no host API key and no provider URL. Only
    // the original auto_memory request can drive a model exchange.
    settings.hostModel = true;
    settings.autoDreamEnabled = false;
    Object.assign(childEnv, {
      LLM_BACKEND: 'openai', LLM_MODEL_NAME: 'steno-host', LLM_API_KEY: 'in-process',
      LLM_BASE_URL: 'http://steno.invalid/v1', STENO_LLM_STREAM: '0',
    });
  } else if (!settings.llmConfigured && (space.autoMemoryEnabled || space.autoDreamEnabled)) {
    logger?.warn?.(`Steno [${space.id}] auto memory will remain queued and dreaming paused: configure LLM_BASE_URL or LLM_API_KEY`);
  }
  const args = ['-I', '-B', '-X', 'utf8', worker, JSON.stringify(settings)];
  let handle;
  try {
    handle = launch(python, args, space.dataDir, childEnv, log, spawnImpl);
  } catch (error) {
    hostModel?.dispose();
    throw error;
  }
  const pid = handle.child.pid;
  const pidFile = join(space.dataDir, 'steno-managed.pid');
  const lifetime = new AbortController();
  let ownsPidFile = false;
  handle.exited.then(code => {
    hostModel?.dispose();
    lifetime.abort(new Error(`Backend exited (${code}); see ${log}`));
    try {
      if (ownsPidFile && readFileSync(pidFile, 'utf8').trim() === String(pid)) unlinkSync(pidFile);
    } catch { /* The PID file is diagnostic only. */ }
  });
  const signals = [lifetime.signal, AbortSignal.timeout(120000)];
  if (signal) signals.push(signal);
  try {
    await waitReady(handle, space, token, fetchImpl, AbortSignal.any(signals));
    await hostModel?.ready;
    handle.assertRunning();
    recordPid(pidFile, pid);
    ownsPidFile = true;
    logger?.info?.(`Steno [${space.id}] managed backend ready (pid=${pid})`);
    return {
      pid, dispose: handle.stop, assertRunning: handle.assertRunning, hostModel,
      dreamEnabled: settings.autoDreamEnabled && settings.llmConfigured,
      get llmConfigured() { return hostModel?.configured ?? settings.llmConfigured; },
    };
  } catch (error) {
    await handle.stop();
    throw error.name === 'AbortError' && error.cause ? error.cause : error;
  }
}
