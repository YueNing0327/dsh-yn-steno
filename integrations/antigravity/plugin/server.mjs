import { lstatSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, isAbsolute, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { direct, inspectExternalSpaces, selectWorkspace, serveRegistry } from './runtime.mjs';

export function resolveServerWorkspace({
  file,
  cwd = process.cwd(),
  fallback,
  homeDir = homedir(),
} = {}) {
  // Only use operator-pinned default workspace when Antigravity spawns the MCP
  // server from a non-workspace directory (e.g. home or app install dir).
  // Never fall back when process.cwd() matches a registered workspace.
  if (file && isAbsolute(file) && fallback && isAbsolute(fallback)) {
    try {
      const stat = lstatSync(direct(file));
      if (!stat.isFile() || stat.nlink !== 1) return cwd;
      const doc = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
      const spaces = inspectExternalSpaces(doc, { homeDir, rootDir: dirname(file) });
      try {
        selectWorkspace(spaces, cwd);
      } catch (err) {
        if (err?.message === 'Unbound Steno workspace') {
          return fallback;
        }
      }
    } catch {
      // Let serveRegistry fail closed with its standard error path.
    }
  }
  return cwd;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const file = process.env.STENO_REGISTRY;
  const cwd = resolveServerWorkspace({
    file,
    cwd: process.cwd(),
    fallback: process.env.STENO_ANTIGRAVITY_DEFAULT_WORKSPACE,
  });
  await serveRegistry({
    file,
    cwd,
    legacy: process.env.STENO_ENABLE_LEGACY_REME_ALIAS === '1',
  });
}
