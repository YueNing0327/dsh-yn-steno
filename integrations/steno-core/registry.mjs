import { existsSync, lstatSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join } from 'node:path';
import { StenoClient } from './client.mjs';
import { canShare } from './definitions.mjs';
import { executeTool, failureResult } from './execute.mjs';
import {
  direct, inspectExternalSpaces, selectWorkspace, verifyHotDirectory, verifyToken, workspaceKey,
} from './space-plan.mjs';

function requireAssignment(space) {
  if (!space || space.invalidConfig || space.fault || space.starting || space.revoked) {
    throw new Error('[' + (space?.id || '?') + '] Steno space unavailable');
  }
  space.assertAvailable?.();
  return space;
}

export async function authorizeRead(owner, readSpace, name, getById, signal) {
  requireAssignment(owner);
  if (readSpace === undefined) return owner;
  if (!canShare(name) || typeof readSpace !== 'string' || readSpace === owner.id ||
      !Array.isArray(owner.sharedReadSpaces) || !owner.sharedReadSpaces.includes(readSpace)) {
    throw new Error('[' + owner.id + '] Access to requested space denied');
  }
  await owner.check(signal);
  requireAssignment(owner);
  return requireAssignment(getById(readSpace));
}

function readRegistry(file) {
  if (!file || !isAbsolute(file)) throw new Error('Expected absolute Steno registry path');
  const stat = lstatSync(direct(file));
  if (!stat.isFile() || stat.nlink !== 1) throw new Error('Invalid Steno registry file');
  return readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
}

// file and cwd must come from trusted host configuration and process identity,
// never the MCP envelope. Pin the complete document for this connection.
export function openRegistry(file, cwd, { fetchImpl } = {}) {
  const snapshot = readRegistry(file);
  const document = JSON.parse(snapshot);
  const spaces = inspectExternalSpaces(document, { homeDir: homedir(), rootDir: dirname(file) });
  const owner = requireAssignment(selectWorkspace(spaces, cwd));
  function assertCurrent() {
    if (readRegistry(file) !== snapshot || selectWorkspace(spaces, cwd) !== owner) {
      throw new Error('Steno binding changed; reconnect');
    }
    verifyToken(owner);
  }
  const rawById = new Map(
    (Array.isArray(document.spaces) ? document.spaces : [])
      .filter(row => row && typeof row.id === 'string')
      .map(row => [row.id.toLowerCase(), row]),
  );
  const hotPoolKey = dir => {
    if (!dir) return '';
    const poolsDir = join(dir, 'pools');
    const resolved = existsSync(join(poolsDir, 'rules.json')) ? poolsDir : dir;
    return workspaceKey(resolved);
  };
  // Collect publisher-managed hotDir policies across ALL spaces so every space
  // sharing the same normalized hotDir (not only the space named under codex.spaces)
  // obeys the exact same publisher protocol and lock.
  const publishersByHotDir = new Map();
  const codexSpaces = document.codex?.spaces && typeof document.codex.spaces === 'object'
    ? document.codex.spaces
    : {};
  for (const [spaceId, entry] of Object.entries(codexSpaces)) {
    const policy = entry?.hotPublisher;
    if (!policy || typeof policy !== 'object' || Array.isArray(policy)) continue;
    const ownerSpace = spaces.find(s => !s.invalidConfig && s.id.toLowerCase() === spaceId.toLowerCase());
    if (!ownerSpace?.hotDir) continue;
    const key = hotPoolKey(ownerSpace.hotDir);
    if (key && !publishersByHotDir.has(key)) {
      publishersByHotDir.set(key, {
        ...structuredClone(policy),
        sourceSpaceId: ownerSpace.id,
        hotDir: ownerSpace.hotDir,
      });
    }
  }
  for (const space of spaces) {
    if (space.invalidConfig) continue;
    const rawRow = rawById.get(space.id.toLowerCase());
    if (rawRow) {
      if (rawRow.readOnly !== undefined && (typeof rawRow.readOnly !== 'boolean' || rawRow.readOnly === true)) {
        space.readOnly = true;
        space.enableWriteTools = false;
      }
      if (rawRow.enableWriteTools !== undefined && (typeof rawRow.enableWriteTools !== 'boolean' || rawRow.enableWriteTools === false)) {
        space.enableWriteTools = false;
      }
      if (rawRow.hotDryRun === true) space.hotDryRun = true;
      if (rawRow.hotEnabled === false) space.hotEnabled = false;
      if (rawRow.enableHotTool === false) space.enableHotTool = false;
      if (Number.isSafeInteger(rawRow.hotMaxTokens) && rawRow.hotMaxTokens >= 256 && rawRow.hotMaxTokens <= 32768) {
        space.hotMaxTokens = rawRow.hotMaxTokens;
      }
      if (rawRow.hotPublisher && typeof rawRow.hotPublisher === 'object' && !Array.isArray(rawRow.hotPublisher)) {
        space.hotPublisher = structuredClone(rawRow.hotPublisher);
      }
    }
    if (!space.hotPublisher && space.hotDir) {
      const sharedPolicy = publishersByHotDir.get(hotPoolKey(space.hotDir));
      if (sharedPolicy) space.hotPublisher = structuredClone(sharedPolicy);
    }
    space.client = new StenoClient(space, { fetchImpl });
    space.assertAvailable = () => {
      assertCurrent();
      if (space !== owner) verifyToken(space);
    };
    space.checkHot = () => verifyHotDirectory(space);
    space.check = async signal => {
      const response = await space.client.request('health_check', {}, space, space.requestTimeoutMs, signal);
      if (!response.ok || response.metadata?.health?.healthy !== true) {
        throw new Error(response.error || '[' + space.id + '] Steno unhealthy');
      }
    };
  }
  async function call(name, args = {}, { legacy = false, signal } = {}) {
    try {
      if (!args || typeof args !== 'object' || Array.isArray(args)) throw new TypeError('Invalid arguments');
      const { readSpace, ...input } = args;
      const target = await authorizeRead(owner, readSpace, name, id => spaces.find(s => s.id === id), signal);
      const result = await executeTool(name, input, { config: target, client: target.client, signal, legacy });
      target.assertAvailable();
      return result;
    } catch (error) {
      return failureResult(error);
    }
  }
  return { document, owner, assertCurrent, call };
}
