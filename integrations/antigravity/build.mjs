import { copyFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('./', import.meta.url));
const integrations = fileURLToPath(new URL('../', import.meta.url));
const SHELL_META_RE = /[\x00-\x1f\x7f"'`$&|;<>%!()^]/;

export function formatHookCommand(nodePath, scriptRelPath) {
  if (typeof nodePath !== 'string' || !nodePath.trim() || SHELL_META_RE.test(nodePath)) {
    throw new Error('Invalid node executable path for hooks.json');
  }
  const trimmed = nodePath.trim();
  return /\s/.test(trimmed) ? `"${trimmed}" ${scriptRelPath}` : `${trimmed} ${scriptRelPath}`;
}

/**
 * Produce an independently installable Google Antigravity native plugin directory
 * with a self-contained core copy and root hooks.json (never a live symlink).
 */
export function buildAntigravityPlugin(destination, {
  nodePath = process.execPath,
  registryFile = '',
  defaultWorkspace = '',
  legacy = false,
} = {}) {
  if (!destination || !isAbsolute(destination)) {
    throw new Error('Supply a new absolute plugin destination directory');
  }
  if (registryFile && !isAbsolute(registryFile)) {
    throw new Error('Expected an absolute path for --registry');
  }
  if (defaultWorkspace && !isAbsolute(defaultWorkspace)) {
    throw new Error('Expected an absolute path for --default-workspace');
  }

  const source = join(root, 'plugin');
  const hookCommand = formatHookCommand(nodePath, './hooks/inject.mjs');

  mkdirSync(destination, { mode: 0o700 }); // Fail closed on existing destinations.

  function copy(src, target) {
    mkdirSync(dirname(target), { recursive: true });
    copyFileSync(src, target);
  }

  for (const file of ['plugin.json', 'server.mjs', 'hooks/inject.mjs']) {
    copy(join(source, file), join(destination, file));
  }

  const core = join(integrations, 'steno-core');
  for (const file of readdirSync(core).filter(item => item.endsWith('.mjs') || item === 'package.json')) {
    copy(join(core, file), join(destination, 'core', file));
  }

  const runtime = readFileSync(join(source, 'runtime.mjs'), 'utf8')
    .replaceAll(/(?:\.\.\/)+steno-core\//g, './core/');
  writeFileSync(join(destination, 'runtime.mjs'), runtime, { flag: 'wx' });

  const mcp = JSON.parse(readFileSync(join(source, 'mcp_config.json'), 'utf8'));
  const server = mcp.mcpServers.steno;
  server.command = nodePath;
  server.args = [join(destination, 'server.mjs')];
  const env = {};
  if (registryFile) env.STENO_REGISTRY = registryFile;
  if (defaultWorkspace) env.STENO_ANTIGRAVITY_DEFAULT_WORKSPACE = defaultWorkspace;
  env.STENO_ENABLE_LEGACY_REME_ALIAS = legacy ? '1' : '0';
  server.env = env;
  const prefix = legacy ? 'reme_' : 'steno_';
  server.tools = {
    [prefix + 'search']: { eager: true },
    [prefix + 'load']: { eager: true },
    [prefix + 'write']: { eager: true },
    [prefix + 'hot_write']: { eager: true },
  };
  writeFileSync(join(destination, 'mcp_config.json'), JSON.stringify(mcp, null, 2) + '\n', { flag: 'wx' });

  const hooks = JSON.parse(readFileSync(join(source, 'hooks.json'), 'utf8'));
  for (const eventName of ['SessionStart', 'PreInvocation']) {
    for (const handler of hooks['steno-hot-layer'][eventName]) {
      handler.command = hookCommand;
    }
  }
  writeFileSync(join(destination, 'hooks.json'), JSON.stringify(hooks, null, 2) + '\n', { flag: 'wx' });

  return destination;
}

function parseCliArgs(argv) {
  let destination = '';
  const options = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--registry') options.registryFile = argv[++i] ?? '';
    else if (arg === '--default-workspace') options.defaultWorkspace = argv[++i] ?? '';
    else if (arg === '--node') options.nodePath = argv[++i] ?? '';
    else if (arg === '--legacy') options.legacy = true;
    else if (!arg.startsWith('--') && !destination) destination = arg;
    else throw new Error('Unknown argument: ' + arg);
  }
  return { destination, options };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const { destination, options } = parseCliArgs(process.argv.slice(2));
  console.log(buildAntigravityPlugin(destination, options));
}
