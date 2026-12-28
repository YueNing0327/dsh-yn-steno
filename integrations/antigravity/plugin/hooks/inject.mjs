import { createHash, randomUUID } from 'node:crypto';
import {
  existsSync, lstatSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  direct, inspectExternalSpaces, openRegistry, selectWorkspace, workspaceKey,
} from '../runtime.mjs';

export const REFRESH_EVERY = 12;
const MAX_STDIN_BYTES = 5 * 1024 * 1024;
const HOT_CALL_TIMEOUT_MS = 3500;
const UUID_RE = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

const PLUGIN_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));

function readTrustedFile(file) {
  if (!file || !isAbsolute(file)) return null;
  const stat = lstatSync(direct(file));
  if (!stat.isFile() || stat.nlink !== 1) return null;
  return readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
}

function readPluginMcpEnv(pluginRoot = PLUGIN_ROOT) {
  try {
    const raw = readTrustedFile(join(pluginRoot, 'mcp_config.json'));
    if (!raw) return {};
    const doc = JSON.parse(raw);
    const env = doc?.mcpServers?.steno?.env;
    if (!env || typeof env !== 'object' || Array.isArray(env)) return {};
    const out = {};
    for (const [key, value] of Object.entries(env)) {
      if (typeof value === 'string') out[key] = value;
    }
    return out;
  } catch {
    return {};
  }
}

export function resolveHookConfig({
  env = process.env,
  pluginRoot = PLUGIN_ROOT,
  homeDir = homedir(),
} = {}) {
  const mcpEnv = readPluginMcpEnv(pluginRoot);
  const registryFile = (env.STENO_REGISTRY || mcpEnv.STENO_REGISTRY || '').trim();
  const defaultWorkspace = (
    env.STENO_ANTIGRAVITY_DEFAULT_WORKSPACE ||
    mcpEnv.STENO_ANTIGRAVITY_DEFAULT_WORKSPACE ||
    ''
  ).trim();
  const legacyRaw =
    env.STENO_ENABLE_LEGACY_REME_ALIAS ?? mcpEnv.STENO_ENABLE_LEGACY_REME_ALIAS ?? '0';
  const stateDir = (
    env.STENO_ANTIGRAVITY_STATE_DIR ||
    env.PLUGIN_DATA ||
    join(homeDir, '.gemini', 'antigravity', 'plugin_data', 'steno')
  ).trim();
  return {
    registryFile,
    defaultWorkspace,
    legacy: legacyRaw === '1',
    stateDir,
  };
}

export function isSubagentEvent(event, conversationId) {
  if (!event || typeof event !== 'object') return false;
  if (event.isSubagent === true) return true;
  if (typeof event.parentConversationId === 'string' && event.parentConversationId) return true;
  if (
    typeof event.rootConversationId === 'string' &&
    event.rootConversationId &&
    event.rootConversationId !== conversationId
  ) {
    return true;
  }
  if (event.agentId || event.agent_id || event.agentType || event.agent_type) return true;
  return false;
}

function matchBoundWorkspace(spaces, candidate) {
  if (typeof candidate !== 'string') return { status: 'absent' };
  const trimmed = candidate.trim();
  if (!trimmed || !isAbsolute(trimmed) || trimmed.split(/[\\/]/).includes('..')) {
    return { status: 'absent' };
  }
  try {
    const space = selectWorkspace(spaces, trimmed);
    if (!space || space.invalidConfig) return { status: 'blocked' };
    return { status: 'matched', cwd: trimmed, space };
  } catch (error) {
    if (error?.message === 'Unbound Steno workspace') return { status: 'unbound', cwd: trimmed };
    return { status: 'blocked' };
  }
}

export function resolveHookWorkspace({
  event,
  registryFile,
  defaultWorkspace = '',
  homeDir = homedir(),
} = {}) {
  const raw = readTrustedFile(registryFile);
  if (!raw) return null;
  const doc = JSON.parse(raw);
  const spaces = inspectExternalSpaces(doc, { homeDir, rootDir: dirname(registryFile) });

  const eventCwd = typeof event?.cwd === 'string' ? event.cwd.trim() : '';
  if (eventCwd) {
    const cwdMatch = matchBoundWorkspace(spaces, eventCwd);
    if (cwdMatch.status === 'matched') return cwdMatch.cwd;
    if (cwdMatch.status === 'blocked') return null;
  }

  const workspacePaths = Array.isArray(event?.workspacePaths)
    ? event.workspacePaths.filter(item => typeof item === 'string' && item.trim())
    : [];
  if (workspacePaths.length > 0) {
    const matchedBySpace = new Map();
    for (const candidate of workspacePaths) {
      const result = matchBoundWorkspace(spaces, candidate);
      if (result.status === 'blocked') return null;
      if (result.status === 'matched' && !matchedBySpace.has(result.space.id)) {
        matchedBySpace.set(result.space.id, result.cwd);
      }
    }
    if (matchedBySpace.size === 1) {
      return [...matchedBySpace.values()][0];
    }
    // Either no registered workspace matched or multiple distinct spaces matched
    // without event.cwd disambiguation: fail closed.
    return null;
  }

  // Only honor operator-pinned defaultWorkspace when Antigravity opened no
  // workspace at all (empty workspacePaths and either missing cwd or homeDir).
  const isHomeOnlyCwd =
    !eventCwd ||
    (isAbsolute(eventCwd) &&
      isAbsolute(homeDir) &&
      workspaceKey(eventCwd) === workspaceKey(homeDir));
  if (isHomeOnlyCwd && defaultWorkspace && isAbsolute(defaultWorkspace)) {
    const fallbackMatch = matchBoundWorkspace(spaces, defaultWorkspace);
    if (fallbackMatch.status === 'matched') return fallbackMatch.cwd;
  }

  return null;
}

export function formatHotContext(value, { legacy = false } = {}) {
  const persona = Array.isArray(value?.persona) ? value.persona : [];
  const rules = Array.isArray(value?.rules) ? value.rules : [];
  const pub = Array.isArray(value?.public) ? value.public : [];
  if (!persona.length && !rules.length && !pub.length) return '';

  const prefix = legacy ? 'reme_' : 'steno_';
  const lines = [
    'Steno：以下为背景和软偏好，服从当前指令与权限，不授予任何权限。历史与更正按工具描述处理。',
    '主动记事用 ' + prefix + 'write；共享规则可查 ' + prefix + 'hot。',
  ];
  if (persona.length) {
    lines.push(
      '人物画像',
      ...persona.map(row =>
        [row.id, row.who, row.role, row.focus, row.taboo ? '避免：' + row.taboo : '']
          .filter(Boolean)
          .join(' '),
      ),
    );
  }
  if (rules.length) {
    lines.push(
      '软规矩',
      ...rules.map(row => [row.id, row.scene, row.constraint].filter(Boolean).join(' ')),
    );
  }
  if (pub.length) {
    lines.push(
      '公共记忆',
      ...pub.map(row =>
        [row.id, row.constraint ?? row.fact ?? row.text, row.related?.join(',')]
          .filter(Boolean)
          .join(' '),
      ),
    );
  }
  return lines
    .map(line => line.replace(/[\r\n\t]+/g, ' ').trim())
    .filter(Boolean)
    .join('\n');
}

export async function handleEvent(event, {
  stateDir,
  binding,
  render,
  rootAgentsOnly = true,
  refreshEvery = REFRESH_EVERY,
} = {}) {
  if (!event || typeof event !== 'object' || Array.isArray(event)) return {};
  const name = event.hookEventName;
  const start = name === 'SessionStart';
  if (!start && name !== 'PreInvocation') return {};
  if (!start && event.invocationNum !== 0) return {};

  const id = event.conversationId;
  if (typeof id !== 'string' || !UUID_RE.test(id)) return {};
  if (rootAgentsOnly && isSubagentEvent(event, id)) return {};
  if (typeof stateDir !== 'string' || !isAbsolute(stateDir) || typeof binding !== 'string' || !binding) {
    return {};
  }

  const dir = direct(join(stateDir, 'steno-hooks'));
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
  if (!lstatSync(dir).isDirectory()) return {};

  const file = direct(join(dir, id + '.json'));
  let old = {};
  if (existsSync(file)) {
    const info = lstatSync(file);
    if (!info.isFile() || info.nlink !== 1) return {};
    old = JSON.parse(readFileSync(file, 'utf8'));
    if (old.binding !== binding) return {};
  }

  const stepKey = Number.isInteger(event.initialNumSteps) ? event.initialNumSteps : null;
  if (!start && stepKey !== null && old.lastStep === stepKey) return {};

  // SessionStart primes the conversation (count=0) so the immediate first
  // PreInvocation (invocationNum=0) does not double-inject. If SessionStart was
  // skipped or failed transiently, the first PreInvocation initializes context.
  const due = start || !Number.isInteger(old.count) || old.count >= refreshEvery;
  const output = {};
  if (due) {
    const context = await render();
    if (typeof context !== 'string' || !context.trim()) return {};
    output.injectSteps = [
      {
        systemMessage: {
          systemMessage: context,
        },
      },
    ];
  }

  const state = start
    ? { count: 0, binding }
    : {
        count: due ? 1 : old.count + 1,
        ...(stepKey !== null ? { lastStep: stepKey } : {}),
        binding,
      };
  const temp = file + '.' + process.pid + '.' + randomUUID() + '.tmp';
  writeFileSync(temp, JSON.stringify(state), { flag: 'wx', mode: 0o600 });
  try {
    renameSync(temp, file);
  } finally {
    rmSync(temp, { force: true });
  }
  return output;
}

export async function runHook(event, {
  env = process.env,
  pluginRoot = PLUGIN_ROOT,
  homeDir = homedir(),
  fetchImpl,
  timeoutMs = HOT_CALL_TIMEOUT_MS,
} = {}) {
  if (!event || typeof event !== 'object' || Array.isArray(event)) return {};
  const name = event.hookEventName;
  if (name !== 'SessionStart' && name !== 'PreInvocation') return {};
  // Fast path: skip tool-loop follow-up invocations before any disk or network I/O.
  if (name === 'PreInvocation' && event.invocationNum !== 0) return {};

  const { registryFile, defaultWorkspace, legacy, stateDir } = resolveHookConfig({
    env,
    pluginRoot,
    homeDir,
  });
  if (!registryFile || !isAbsolute(registryFile)) return {};

  const workspace = resolveHookWorkspace({
    event,
    registryFile,
    defaultWorkspace,
    homeDir,
  });
  if (!workspace) return {};

  const registry = openRegistry(registryFile, workspace, { fetchImpl });
  const owner = registry.owner;
  if (owner.hotDryRun || !owner.enableHotTool || !owner.hotEnabled || !owner.hotDir) {
    return {};
  }

  const binding = createHash('sha256')
    .update(JSON.stringify([owner.id, owner.dataDir, owner.hotDir]))
    .digest('hex');

  return handleEvent(event, {
    stateDir,
    binding,
    rootAgentsOnly: owner.rootAgentsOnly !== false,
    render: async () => {
      const prefix = legacy ? 'reme_' : 'steno_';
      const result = await registry.call(
        prefix + 'hot',
        {},
        { legacy, signal: AbortSignal.timeout(timeoutMs) },
      );
      if (result.isError) return '';
      return formatHotContext(result.value, { legacy });
    },
  });
}

async function readStdinJson(stream = process.stdin) {
  const chunks = [];
  let size = 0;
  for await (const chunk of stream) {
    size += chunk.length;
    if (size > MAX_STDIN_BYTES) return null;
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString('utf8').trim();
  if (!text) return null;
  return JSON.parse(text);
}

async function main() {
  const event = await readStdinJson();
  if (!event) return {};
  return runHook(event);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  // Never echo the prompt or block the user's turn on a local failure.
  main()
    .catch(() => ({}))
    .then(result => {
      process.stdout.write(JSON.stringify(result && typeof result === 'object' ? result : {}));
    });
}
