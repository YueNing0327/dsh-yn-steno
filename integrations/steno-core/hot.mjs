import { createHash, randomUUID } from 'node:crypto';
import {
  closeSync, existsSync, fsyncSync, lstatSync, mkdirSync, mkdtempSync, openSync, readdirSync,
  readFileSync, renameSync, rmdirSync, rmSync, unlinkSync, writeFileSync,
} from 'node:fs';
import { dirname, isAbsolute, join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { DEFAULT_HOT_MAX_TOKENS } from './config.mjs';
import { acquireLease } from './lease.mjs';
import { direct, normalizeWorkspaceDir, verifyHotDirectory } from './space-plan.mjs';
import { containsCredential } from './write.mjs';

const HOT_HISTORY_FILE = '.steno-hot-history.jsonl';
const HOT_LOCK_FILE = '.steno-hot.lock';
const PUBLISHER_LOCK_DIR = '.set-rule.lock';
const MAX_HISTORY_RECORDS = 200;
const EXTRA_CREDENTIAL_RE = /\b(?:AIza[0-9A-Za-z_-]{30,}|AQ\.Ab8[\w.-]{20,})\b/;
const CONTROL_CHAR_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\p{Cs}]/u;
const PUBLISHER_KEYS = ['persona', 'rules'];

const sha256 = data => createHash('sha256').update(data).digest('hex');

function resolveHotRoot(hotDir) {
  return existsSync(join(hotDir, 'pools', 'rules.json')) ? join(hotDir, 'pools') : hotDir;
}

function shanghaiDate() {
  return new Date(Date.now() + 8 * 3600000).toISOString().slice(0, 10);
}

export function containsHotCredential(value) {
  return typeof value === 'string' && (containsCredential(value) || EXTRA_CREDENTIAL_RE.test(value));
}

export function heuristicCountTokens(text) {
  if (!text) return 0;
  let tokens = 0;
  let asciiRun = 0;
  for (const ch of text) {
    const code = ch.codePointAt(0);
    if (code <= 0x7f) {
      if (/\s/.test(ch)) {
        if (asciiRun > 0) {
          tokens += Math.ceil(asciiRun / 4);
          asciiRun = 0;
        }
      } else {
        asciiRun += 1;
      }
    } else {
      if (asciiRun > 0) {
        tokens += Math.ceil(asciiRun / 4);
        asciiRun = 0;
      }
      tokens += 1;
    }
  }
  if (asciiRun > 0) tokens += Math.ceil(asciiRun / 4);
  return tokens;
}

function sanitizeLineField(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replace(/[\r\n\t]+/g, ' ')
    .trim();
}

function formatEntryLine(pool, row) {
  if (pool === 'public') {
    const body = row.fact ?? row.text ?? row.constraint ?? '';
    return '- [' + sanitizeLineField(row.id) + '] ' + sanitizeLineField(body);
  }
  if (pool === 'rules') {
    const priority = [1, 2, 3, 4].includes(row.priority) ? row.priority : 2;
    return `- [${sanitizeLineField(row.id)}][P${priority}] ${sanitizeLineField(row.scene)} -> ${sanitizeLineField(row.constraint)} 〔${sanitizeLineField(row.anchor)}〕`;
  }
  return `- ${sanitizeLineField(row.who)}：称呼=${sanitizeLineField(row.who)} 角色=${sanitizeLineField(row.role)} 禁区=${sanitizeLineField(row.taboo)} 关注=${sanitizeLineField(row.focus)}`;
}

export function estimateHotTokens({ rules = [], persona = [], public: facts = [] } = {}) {
  const ruleLines = rules.map(row => formatEntryLine('rules', row));
  const personaLines = persona.map(row => formatEntryLine('persona', row));
  const publicLines = facts.map(row => formatEntryLine('public', row));
  const frame = [
    '<steno-hot v="1">',
    '<rules>',
    ...ruleLines,
    '</rules>',
    '<persona>',
    ...personaLines,
    '</persona>',
    ...(publicLines.length ? ['<public>', ...publicLines, '</public>'] : []),
    '</steno-hot>',
  ].join('\n');
  return heuristicCountTokens(frame);
}

// Published pools only. In a publisher tree public.json in the parent is
// editable source, not a release. Its public facts are compiled into rules.
export function lookupHot(hotDir, query = '') {
  verifyHotDirectory({ hotDir });
  const root = resolveHotRoot(hotDir);
  function read(key) {
    const file = join(root, key + '.json');
    if (key === 'public' && !existsSync(file)) return [];
    const rows = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
    if (!Array.isArray(rows) || rows.some(row => !row || typeof row.id !== 'string' || !row.id.trim())) {
      throw new Error('Invalid published ' + key);
    }
    return rows;
  }

  const persona = read('persona');
  const all = read('rules');
  const rules = all.filter(row => !row.related);
  const facts = all.filter(row => row.related).concat(read('public'));
  const links = row => row.related ?? [...(row.people ?? []), ...(row.rules ?? [])];
  const q = query.trim().toLowerCase();
  const matches = row => !q || row.id.toLowerCase() === q ||
    ['who', 'role', 'scene', 'constraint', 'focus', 'taboo', 'anchor', 'title', 'fact', 'text']
      .some(key => typeof row[key] === 'string' && row[key].toLowerCase().includes(q));
  const selected = new Set([...persona, ...rules].filter(matches).map(row => row.id));
  const related = facts.filter(row => matches(row) || links(row).some(key => selected.has(key)));
  for (const row of related) for (const key of links(row)) selected.add(key);
  const include = row => selected.has(row.id);
  return { persona: persona.filter(include), rules: rules.filter(include), public: related };
}

function readStrictBytes(file) {
  if (!isAbsolute(file)) throw new Error('Expected absolute path');
  const info = lstatSync(direct(file));
  if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid hot-layer file link');
  return readFileSync(file);
}

function parseJsonBytes(buf) {
  return JSON.parse(buf.toString('utf8').replace(/^\uFEFF/, ''));
}

function readPoolForWrite(root, key) {
  const file = direct(join(root, key + '.json'));
  const info = lstatSync(file, { throwIfNoEntry: false });
  if (!info) return { file, rows: [], rawBytes: null, existed: false };
  if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid hot-layer file: ' + key + '.json');
  const rawBytes = readFileSync(file);
  const parsed = parseJsonBytes(rawBytes);
  const rows = key === 'public' && parsed && !Array.isArray(parsed) && Array.isArray(parsed.public)
    ? parsed.public
    : parsed;
  if (!Array.isArray(rows) || rows.some(row => !row || typeof row.id !== 'string' || !row.id.trim())) {
    throw new Error('Invalid published ' + key);
  }
  return { file, rows, rawBytes, existed: true };
}

function writeFileAtomic(file, content) {
  direct(file);
  const existing = lstatSync(file, { throwIfNoEntry: false });
  if (existing && (!existing.isFile() || existing.nlink !== 1)) {
    throw new Error('Invalid hot-layer file target');
  }
  const buf = Buffer.isBuffer(content) ? content : Buffer.from(String(content), 'utf8');
  const temp = file + '.' + randomUUID() + '.tmp';
  const fd = openSync(temp, 'wx', 0o600);
  try {
    try {
      writeFileSync(fd, buf);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(temp, file);
  } finally {
    if (existsSync(temp)) unlinkSync(temp);
  }
}

/** CAS atomic replace: refuses to overwrite if disk changed concurrently. */
function replaceChecked(file, expectedBytes, nextBytes) {
  direct(file);
  const currentInfo = lstatSync(file, { throwIfNoEntry: false });
  if (expectedBytes === null) {
    if (currentInfo) throw new Error('Hot-layer file changed concurrently');
  } else {
    if (!currentInfo || !currentInfo.isFile() || currentInfo.nlink !== 1) {
      throw new Error('Hot-layer file changed concurrently');
    }
    if (!readFileSync(file).equals(expectedBytes)) {
      throw new Error('Hot-layer file changed concurrently');
    }
  }
  if (nextBytes === null) {
    if (currentInfo) unlinkSync(file);
    return;
  }
  writeFileAtomic(file, nextBytes);
}

function readHistory(root) {
  const file = direct(join(root, HOT_HISTORY_FILE));
  const info = lstatSync(file, { throwIfNoEntry: false });
  if (!info) return { file, records: [], rawBytes: null };
  if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid hot-layer history file');
  const rawBytes = readFileSync(file);
  const raw = rawBytes.toString('utf8').replace(/^\uFEFF/, '').trim();
  if (!raw) return { file, records: [], rawBytes };
  const records = [];
  for (const line of raw.split(/\r?\n/)) {
    if (!line.trim()) continue;
    records.push(JSON.parse(line));
  }
  return { file, records, rawBytes };
}

function cleanText(value) {
  if (typeof value !== 'string') return undefined;
  const normalized = value.replace(/[\r\n\t]+/g, ' ').trim();
  return normalized || undefined;
}

function validateInputValues(args) {
  if (containsHotCredential(JSON.stringify(args))) {
    throw new Error('Potential credential in hot-layer entry');
  }
  for (const value of Object.values(args)) {
    const items = Array.isArray(value) ? value : [value];
    for (const item of items) {
      if (typeof item !== 'string') continue;
      if (containsHotCredential(item)) throw new Error('Potential credential in hot-layer entry');
      if (CONTROL_CHAR_RE.test(item)) throw new Error('Invalid control character in hot-layer entry');
    }
  }
}

function collectAllIds(pools) {
  const map = new Map();
  for (const [poolName, rows] of Object.entries(pools)) {
    for (const row of rows) {
      const section = poolName === 'rules' && Array.isArray(row.related) ? 'public' : poolName;
      map.set(row.id.toLowerCase(), { id: row.id, section, pool: poolName });
    }
  }
  return map;
}

function generateNextId(section, existingIds) {
  const spec = section === 'rules' ? { prefix: 'R', pad: 2 }
    : section === 'public' ? { prefix: 'P', pad: 2 }
    : { prefix: 'U', pad: 1 };
  const pattern = new RegExp('^' + spec.prefix + '(\\d+)$', 'i');
  let max = 0;
  for (const { id } of existingIds.values()) {
    const match = pattern.exec(id);
    if (match) {
      const num = Number.parseInt(match[1], 10);
      if (Number.isSafeInteger(num) && num > max) max = num;
    }
  }
  let next = max + 1;
  for (;;) {
    const candidate = spec.prefix + (spec.pad > 1 ? String(next).padStart(spec.pad, '0') : String(next));
    if (!existingIds.has(candidate.toLowerCase())) return candidate;
    next += 1;
  }
}

function locateEntry(pools, section, id) {
  const lower = id.toLowerCase();
  if (section === 'rules') {
    const index = pools.rules.findIndex(row => row.id.toLowerCase() === lower);
    if (index >= 0) return { pool: 'rules', index, entry: pools.rules[index] };
    return null;
  }
  if (section === 'persona') {
    const index = pools.persona.findIndex(row => row.id.toLowerCase() === lower);
    if (index >= 0) return { pool: 'persona', index, entry: pools.persona[index] };
    return null;
  }
  const pubIndex = pools.public.findIndex(row => row.id.toLowerCase() === lower);
  if (pubIndex >= 0) return { pool: 'public', index: pubIndex, entry: pools.public[pubIndex] };
  const ruleIndex = pools.rules.findIndex(row => row.id.toLowerCase() === lower && Array.isArray(row.related));
  if (ruleIndex >= 0) return { pool: 'rules', index: ruleIndex, entry: pools.rules[ruleIndex] };
  return null;
}

function buildEntry(section, id, args, existing, targetPool) {
  const dateAnchor = '热层写入 ' + shanghaiDate();
  if (section === 'rules' || (section === 'public' && targetPool === 'rules')) {
    const compiledPublic = section === 'public' && targetPool === 'rules';
    const scene = cleanText(args.scene ?? args.title) ?? existing?.scene ?? (compiledPublic ? '公共记忆' : '通用');
    const constraint = cleanText(args.constraint ?? args.rule ?? args.fact ?? args.text) ?? existing?.constraint;
    if (!constraint) {
      throw new Error('constraint (or rule) is required for hot-layer rules entry');
    }
    const anchor = cleanText(args.anchor) ?? existing?.anchor ?? dateAnchor;
    const priority = args.priority ?? existing?.priority ?? (compiledPublic ? 3 : 2);
    const entry = { ...(existing ? structuredClone(existing) : {}), id, priority, scene, constraint, anchor };
    if (args.related !== undefined) entry.related = args.related.map(item => cleanText(item)).filter(Boolean);
    return entry;
  }
  if (section === 'persona') {
    const who = cleanText(args.who ?? args.title) ?? existing?.who;
    if (!who) {
      throw new Error('who (or title) is required for hot-layer persona entry');
    }
    const role = cleanText(args.role) ?? existing?.role ?? '未指定';
    const taboo = cleanText(args.taboo ?? args.constraint ?? args.rule) ?? existing?.taboo ?? '无';
    const focus = cleanText(args.focus ?? args.scene ?? args.text) ?? existing?.focus ?? '通用';
    const priority = args.priority ?? existing?.priority ?? 2;
    return { ...(existing ? structuredClone(existing) : {}), id, priority, who, role, taboo, focus };
  }
  const fact = cleanText(args.fact ?? args.text ?? args.constraint ?? args.rule)
    ?? existing?.fact ?? existing?.text ?? existing?.constraint;
  if (!fact) {
    throw new Error('fact (or text/constraint) is required for hot-layer public entry');
  }
  const priority = args.priority ?? existing?.priority ?? 3;
  const title = cleanText(args.title ?? args.scene) ?? existing?.title;
  const anchor = cleanText(args.anchor) ?? existing?.anchor ?? dateAnchor;
  const related = args.related !== undefined
    ? args.related.map(item => cleanText(item)).filter(Boolean)
    : existing?.related;
  const entry = { ...(existing ? structuredClone(existing) : {}), id, priority, fact, anchor };
  if (title) entry.title = title;
  if (related?.length) entry.related = related;
  return entry;
}

/**
 * Defensive filesystem detection for publisher-managed shared hot pools
 * (content/public.json + content/release.json or content/original*).
 */
export function isPublisherManagedHotDir(hotDir) {
  if (!hotDir) return false;
  const root = resolveHotRoot(hotDir);
  const base = dirname(root);
  if (base === root) return false;
  const hasSource = existsSync(join(base, 'public.json'));
  if (!hasSource) return false;
  if (existsSync(join(base, 'release.json'))) return true;
  try {
    return readdirSync(base).some(name => /^original(?:$|[-_])/i.test(name));
  } catch {
    return false;
  }
}

/**
 * Exact compile() matching integrations/codex/plugins/steno/lib/publication.mjs
 * so compiled persona.json / rules.json and release.json hashes are 100% invariant.
 */
function compilePublisherCatalog(input, catalog, knownSources) {
  const { rules, persona } = structuredClone(input);
  const ids = new Set([...rules, ...persona].map(row => row.id));
  if (ids.size !== rules.length + persona.length) throw new Error('Duplicate IDs in original hot pools');
  if (catalog?.profile?.id !== 'U1') throw new Error('Invalid publisher catalog profile');
  const u1 = persona.find(person => person.id === 'U1');
  if (!u1) throw new Error('Missing U1 in original persona');
  Object.assign(u1, catalog.profile);
  if (!catalog.additional?.id || ids.has(catalog.additional.id)) {
    throw new Error('Invalid or duplicate additional persona in publisher catalog');
  }
  persona.push(structuredClone(catalog.additional));
  ids.add(catalog.additional.id);
  for (const rule of catalog.additionalRules ?? []) {
    if (!/^R\d+$/.test(rule?.id) || ids.has(rule.id) || !String(rule.scene ?? '').trim() || !String(rule.constraint ?? '').trim()) {
      throw new Error('Invalid additionalRule in publisher catalog: ' + String(rule?.id ?? '?'));
    }
    ids.add(rule.id);
    rules.push(structuredClone(rule));
  }
  for (const [id, constraint] of Object.entries(catalog.rules ?? {})) {
    const target = rules.find(rule => rule.id === id);
    if (!target) throw new Error('Unknown catalog rule override: ' + id);
    target.constraint = constraint;
  }
  for (const fact of catalog.public ?? []) {
    if (!/^P\d\d$/.test(fact?.id) || ids.has(fact.id) || !String(fact.fact ?? '').trim() || !String(fact.title ?? '').trim()) {
      throw new Error('Invalid public fact in publisher catalog');
    }
    ids.add(fact.id);
    if (!Array.isArray(fact.sources) || !fact.sources.length || (knownSources && !fact.sources.every(key => knownSources.has(key)))) {
      throw new Error('Unknown source reference in publisher catalog: ' + fact.id);
    }
    if (!Array.isArray(fact.people) || !fact.people.length || !fact.people.every(key => persona.some(row => row.id === key))) {
      throw new Error('Unknown person reference in publisher catalog: ' + fact.id);
    }
    if (!Array.isArray(fact.rules) || !fact.rules.length || !fact.rules.every(key => rules.some(row => row.id === key && key.startsWith('R')))) {
      throw new Error('Unknown rule reference in publisher catalog: ' + fact.id);
    }
    rules.push({
      id: fact.id,
      priority: 3,
      scene: '公共记忆 · ' + fact.title,
      constraint: fact.fact,
      anchor: '关联画像 ' + fact.people.join('/') + '，软规矩 ' + fact.rules.join('/'),
      related: [...fact.people, ...fact.rules],
    });
  }
  return { rules, persona };
}

async function withPublisherLock(base, signal, run) {
  const lockDir = direct(join(base, PUBLISHER_LOCK_DIR));
  let acquired = false;
  for (let attempt = 0; attempt < 15; attempt += 1) {
    signal?.throwIfAborted();
    try {
      mkdirSync(lockDir, { mode: 0o700 });
      acquired = true;
      break;
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
      if (attempt === 14) {
        throw new Error('Steno hot-layer publisher locked; retry shortly.');
      }
      await sleep(20);
    }
  }
  try {
    return await run();
  } finally {
    if (acquired) {
      try { rmdirSync(lockDir); } catch { /* ignore cleanup failure */ }
    }
  }
}

async function writePublisherManagedHotEntry(args, { config, signal, root, hooks }) {
  const policy = config.hotPublisher;
  if (!policy || typeof policy !== 'object') {
    throw new Error(
      'Hot-layer pool is publisher-managed (public.json + release.json detected) but hotPublisher policy is not configured; raw overwrite refused.',
    );
  }
  const section = args.section ?? 'rules';
  const action = args.action ?? 'upsert';
  if (section !== 'rules') {
    throw new Error(
      `Publisher-managed hot pool supports section="rules" only (got "${section}"); refusing to break release.json integrity.`,
    );
  }
  if (action !== 'upsert') {
    throw new Error(
      `Publisher-managed hot pool does not support action="${action}"; only rules upsert on additionalRules is permitted.`,
    );
  }

  const maxTokens = config.hotMaxTokens ?? DEFAULT_HOT_MAX_TOKENS;
  const live = normalizeWorkspaceDir(root);
  const base = dirname(live);
  const original = normalizeWorkspaceDir(policy.originalDir);
  if (original === live) throw new Error('Invalid publisher originalDir');
  if (!Array.isArray(policy.baseline) || policy.baseline.length !== 2) {
    throw new Error('Invalid publisher baseline configuration');
  }

  const sourceFile = join(base, 'public.json');
  const receiptFile = join(base, 'release.json');
  const readPoolBytes = dir => PUBLISHER_KEYS.map(key => readStrictBytes(join(dir, key + '.json')));

  return withPublisherLock(base, signal, async () => {
    // 1. Verify baseline, receipt, budgetModule SHA, and source-vs-live compile invariance
    const originalBytes = readPoolBytes(original);
    if (!isDeepStrictEqual(originalBytes.map(sha256), policy.baseline)) {
      throw new Error('Hot-layer publisher baseline mismatch; reconcile before editing');
    }
    const beforeSourceBytes = readStrictBytes(sourceFile);
    const catalog = parseJsonBytes(beforeSourceBytes);
    const beforeReceiptBytes = existsSync(direct(receiptFile)) ? readStrictBytes(receiptFile) : null;
    const oldLiveBytes = readPoolBytes(live);
    const expectedLiveHashes = beforeReceiptBytes ? parseJsonBytes(beforeReceiptBytes).hashes : policy.baseline;
    if (!isDeepStrictEqual(oldLiveBytes.map(sha256), expectedLiveHashes)) {
      throw new Error('Hot-layer release.json hash mismatch; reconcile before editing');
    }

    let knownSources = null;
    if (policy.mapFile) {
      const mapDoc = parseJsonBytes(readStrictBytes(policy.mapFile));
      knownSources = new Set(
        (Array.isArray(mapDoc?.nodes) ? mapDoc.nodes : [])
          .filter(node => node?.file && existsSync(node.file))
          .map(node => node.id),
      );
    }

    const originalParsed = { persona: parseJsonBytes(originalBytes[0]), rules: parseJsonBytes(originalBytes[1]) };
    const currentParsed = { persona: parseJsonBytes(oldLiveBytes[0]), rules: parseJsonBytes(oldLiveBytes[1]) };
    const compiledCurrent = compilePublisherCatalog(originalParsed, catalog, knownSources);
    if (!isDeepStrictEqual(compiledCurrent, currentParsed)) {
      throw new Error('Unpublished hot-layer changes detected; reconcile before editing');
    }

    // 2. Apply upsert to catalog.additionalRules (never mutating protected base rules)
    const additions = (catalog.additionalRules ??= []);
    const allIds = collectAllIds({ rules: currentParsed.rules, persona: currentParsed.persona, public: [] });
    const protectedIds = new Set(
      [...originalParsed.rules, ...originalParsed.persona].map(row => row.id.toLowerCase()),
    );
    const supersedes = cleanText(args.supersedes);
    const explicitId = cleanText(args.id);

    let resultAction;
    let resultId;
    let supersededId;
    let finalEntry;

    if (supersedes) {
      if (protectedIds.has(supersedes.toLowerCase())) {
        throw new Error(`Rule "${supersedes}" is a protected base rule in publisher-managed pool`);
      }
      const addIdx = additions.findIndex(row => row.id.toLowerCase() === supersedes.toLowerCase());
      if (addIdx < 0) {
        throw new Error('Hot-layer rule to supersede not found in additionalRules: ' + supersedes);
      }
      const before = structuredClone(additions[addIdx]);
      const nextId = explicitId ?? before.id;
      if (!/^R\d+$/.test(nextId)) {
        throw new Error('Publisher-managed rule id must match R<digits> (e.g. R32)');
      }
      if (nextId.toLowerCase() !== before.id.toLowerCase() && allIds.has(nextId.toLowerCase())) {
        throw new Error(`Hot-layer id "${nextId}" already exists`);
      }
      const built = buildEntry('rules', nextId, args, before, 'rules');
      delete built.related;
      if (isDeepStrictEqual(before, built)) {
        return {
          scope: config.id ?? 'default',
          action: 'unchanged',
          section: 'rules',
          id: before.id,
          entry: before,
          tokens: beforeReceiptBytes ? parseJsonBytes(beforeReceiptBytes).tokens : estimateHotTokens(currentParsed),
          maxTokens,
          itemCount: currentParsed.rules.length + currentParsed.persona.length,
          revision: null,
          publisherManaged: true,
          effectiveFrom: 'next_session',
          injectedRefresh: false,
        };
      }
      additions.splice(addIdx, 1, built);
      resultAction = 'superseded';
      resultId = built.id;
      supersededId = before.id;
      finalEntry = built;
    } else if (explicitId) {
      if (!/^R\d+$/.test(explicitId)) {
        throw new Error('Publisher-managed rule id must match R<digits> (e.g. R32)');
      }
      if (protectedIds.has(explicitId.toLowerCase())) {
        throw new Error(`Rule "${explicitId}" is a protected base rule in publisher-managed pool`);
      }
      const addIdx = additions.findIndex(row => row.id.toLowerCase() === explicitId.toLowerCase());
      if (addIdx >= 0) {
        const before = structuredClone(additions[addIdx]);
        const built = buildEntry('rules', before.id, args, before, 'rules');
        delete built.related;
        if (isDeepStrictEqual(before, built)) {
          return {
            scope: config.id ?? 'default',
            action: 'unchanged',
            section: 'rules',
            id: before.id,
            entry: before,
            tokens: beforeReceiptBytes ? parseJsonBytes(beforeReceiptBytes).tokens : estimateHotTokens(currentParsed),
            maxTokens,
            itemCount: currentParsed.rules.length + currentParsed.persona.length,
            revision: null,
            publisherManaged: true,
            effectiveFrom: 'next_session',
            injectedRefresh: false,
          };
        }
        additions.splice(addIdx, 1, built);
        resultAction = 'updated';
        resultId = built.id;
        finalEntry = built;
      } else {
        if (allIds.has(explicitId.toLowerCase())) {
          throw new Error(`Hot-layer id "${explicitId}" already exists`);
        }
        const built = buildEntry('rules', explicitId, args, null, 'rules');
        delete built.related;
        additions.push(built);
        resultAction = 'created';
        resultId = built.id;
        finalEntry = built;
      }
    } else {
      const candidateScene = cleanText(args.scene ?? args.title) ?? '通用';
      const candidateConstraint = cleanText(args.constraint ?? args.rule ?? args.fact ?? args.text);
      const duplicate = candidateConstraint && currentParsed.rules.find(
        row => !row.related && row.scene === candidateScene && row.constraint === candidateConstraint,
      );
      if (duplicate) {
        return {
          scope: config.id ?? 'default',
          action: 'unchanged',
          section: 'rules',
          id: duplicate.id,
          entry: duplicate,
          tokens: beforeReceiptBytes ? parseJsonBytes(beforeReceiptBytes).tokens : estimateHotTokens(currentParsed),
          maxTokens,
          itemCount: currentParsed.rules.length + currentParsed.persona.length,
          revision: null,
          publisherManaged: true,
          effectiveFrom: 'next_session',
          injectedRefresh: false,
        };
      }
      const generatedId = generateNextId('rules', allIds);
      const built = buildEntry('rules', generatedId, args, null, 'rules');
      delete built.related;
      additions.push(built);
      resultAction = 'created';
      resultId = built.id;
      finalEntry = built;
    }

    // 3. Recompile candidate pools & validate budget via pinned budgetModule + heuristic check
    const draft = compilePublisherCatalog(originalParsed, catalog, knownSources);
    const nextSourceBytes = Buffer.from(JSON.stringify(catalog, null, 2) + '\n', 'utf8');
    const nextLiveBytes = PUBLISHER_KEYS.map(key => Buffer.from(JSON.stringify(draft[key], null, 2) + '\n', 'utf8'));

    let packTokens;
    let packCount = draft.rules.length + draft.persona.length;
    let packTextSha;
    let packFn = null;

    if (policy.budgetModule) {
      const budgetBytes = readStrictBytes(policy.budgetModule);
      if (policy.budgetSHA256 && sha256(budgetBytes) !== policy.budgetSHA256) {
        throw new Error('Hot-layer publisher budgetModule SHA-256 mismatch');
      }
      const mod = await import(pathToFileURL(policy.budgetModule).href);
      packFn = mod.packPools;
      if (typeof packFn !== 'function') throw new Error('Invalid publisher budgetModule');
    }

    const stage = mkdtempSync(join(base, 'stage-'));
    let stagePack;
    try {
      for (const [idx, key] of PUBLISHER_KEYS.entries()) {
        writeFileSync(join(stage, key + '.json'), nextLiveBytes[idx], { flag: 'wx', mode: 0o600 });
      }
      if (packFn) {
        stagePack = packFn(stage);
        if (stagePack.skipped?.length > 0 || stagePack.included?.length !== packCount) {
          throw new Error(
            `Hot-layer token budget exceeded (${stagePack.tokens} > ${maxTokens} tokens or items skipped). Shorten the entry or update existing rules first.`,
          );
        }
        packTokens = stagePack.tokens;
        packTextSha = sha256(stagePack.text);
      } else {
        packTokens = estimateHotTokens({ rules: draft.rules, persona: draft.persona, public: [] });
        packTextSha = sha256(JSON.stringify(draft));
      }
    } finally {
      rmSync(stage, { recursive: true, force: true });
    }

    if (!Number.isSafeInteger(packTokens) || packTokens < 0 || packTokens > maxTokens) {
      throw new Error(
        `Hot-layer token budget exceeded (${packTokens} > ${maxTokens} tokens). Shorten the entry or update existing rules first.`,
      );
    }

    const report = {
      mode: '--publish',
      tokens: packTokens,
      count: packCount,
      hashes: nextLiveBytes.map(sha256),
      sha256: packTextSha,
    };
    const nextReceiptBytes = Buffer.from(JSON.stringify(report, null, 2) + '\n', 'utf8');

    // 4. Transactional CAS commit across public.json -> pools/{persona,rules}.json -> release.json
    // with automatic reverse CAS rollback on ANY failure.
    const written = [];
    const commitStep = (file, expected, next) => {
      replaceChecked(file, expected, next);
      written.push({ file, expected, next });
    };

    try {
      config.assertAvailable?.();
      commitStep(sourceFile, beforeSourceBytes, nextSourceBytes);
      for (const [idx, key] of PUBLISHER_KEYS.entries()) {
        if (nextLiveBytes[idx].equals(oldLiveBytes[idx])) continue;
        hooks?.beforePoolReplace?.(key);
        commitStep(join(live, key + '.json'), oldLiveBytes[idx], nextLiveBytes[idx]);
      }
      if (packFn && stagePack) {
        const livePack = packFn(live);
        if (livePack.text !== stagePack.text) {
          throw new Error('Hot-layer live pool verification failed after publish');
        }
      }
      if (!isDeepStrictEqual(readPoolBytes(live).map(sha256), report.hashes)) {
        throw new Error('Hot-layer live pool hash verification failed after publish');
      }
      hooks?.beforeReceiptReplace?.();
      commitStep(receiptFile, beforeReceiptBytes, nextReceiptBytes);
    } catch (error) {
      for (const step of written.reverse()) {
        try { replaceChecked(step.file, step.next, step.expected); }
        catch { /* Best-effort CAS rollback; never clobber concurrent external edits. */ }
      }
      throw error;
    }

    return {
      scope: config.id ?? 'default',
      action: resultAction,
      section: 'rules',
      id: resultId,
      ...(supersededId ? { supersedes: supersededId } : {}),
      entry: finalEntry,
      tokens: packTokens,
      maxTokens,
      itemCount: packCount,
      revision: report.sha256,
      publisherManaged: true,
      effectiveFrom: 'next_session',
      injectedRefresh: false,
    };
  });
}

function withHotLock(root, run) {
  const lockFile = direct(join(root, HOT_LOCK_FILE));
  let ownership;
  try {
    const existing = lstatSync(lockFile, { throwIfNoEntry: false });
    if (existing && (!existing.isFile() || existing.nlink !== 1 || existing.size > 128)) {
      throw new Error('Invalid hot-layer lock');
    }
    ownership = acquireLease(lockFile);
  } catch {
    throw new Error('Steno hot-layer write locked or unsafe. Check before retrying.');
  }
  try {
    return run();
  } finally {
    direct(lockFile);
    unlinkSync(ownership());
  }
}

/**
 * Atomically persist a hot-layer mutation to disk (create/update/supersede/remove/rollback).
 * Strictly disk-only: never clears or refreshes current-session prompt snapshots or hook state,
 * preserving prefix/KV cache until the next session starts.
 */
export async function writeHotEntry(args = {}, { config, signal, _testHooks } = {}) {
  if (!config?.hotDir || config.hotEnabled === false || config.enableHotTool === false) {
    throw new Error('Steno hot-layer is not configured or disabled');
  }
  if (config.enableWriteTools === false || config.readOnly === true) {
    throw new Error('Steno hot-layer write is disabled (read-only)');
  }
  if (config.hotDryRun === true) {
    throw new Error('Steno hot-layer write is disabled when hotDryRun is enabled');
  }

  signal?.throwIfAborted();
  validateInputValues(args);
  verifyHotDirectory({ hotDir: config.hotDir });
  const root = direct(resolveHotRoot(config.hotDir));

  // Route publisher-managed pools through the unified publisher transaction
  // (or fail closed if publisher markers exist without hotPublisher config).
  if (config.hotPublisher || isPublisherManagedHotDir(config.hotDir)) {
    return writePublisherManagedHotEntry(args, { config, signal, root, hooks: _testHooks });
  }

  const section = args.section ?? 'rules';
  const action = args.action ?? 'upsert';
  const maxTokens = config.hotMaxTokens ?? DEFAULT_HOT_MAX_TOKENS;
  const reason = cleanText(args.reason);

  return withHotLock(root, () => {
    const loaded = {
      rules: readPoolForWrite(root, 'rules'),
      persona: readPoolForWrite(root, 'persona'),
      public: readPoolForWrite(root, 'public'),
    };
    // Read & validate history file BEFORE touching any target pool file.
    const historyState = readHistory(root);
    const pools = {
      rules: loaded.rules.rows.map(row => structuredClone(row)),
      persona: loaded.persona.rows.map(row => structuredClone(row)),
      public: loaded.public.rows.map(row => structuredClone(row)),
    };
    const allIds = collectAllIds(pools);

    let targetPool = section;
    let resultAction;
    let resultId;
    let finalEntry = null;
    let historyRecord = null;
    let supersededId;
    let revertedRev;

    if (action === 'remove') {
      const lookupId = cleanText(args.id ?? args.supersedes);
      if (!lookupId) throw new Error('id is required for remove');
      const found = locateEntry(pools, section, lookupId);
      if (!found) throw new Error('Hot-layer entry not found: ' + lookupId);
      targetPool = found.pool;
      const before = structuredClone(found.entry);
      pools[targetPool].splice(found.index, 1);
      resultAction = 'removed';
      resultId = before.id;
      finalEntry = null;
      historyRecord = {
        rev: randomUUID(),
        at: new Date().toISOString(),
        action: 'remove',
        section,
        targetPool,
        id: before.id,
        before,
        after: null,
        ...(reason ? { reason } : {}),
      };
    } else if (action === 'rollback') {
      const { records } = historyState;
      const reverted = new Set(
        records.filter(rec => rec?.action === 'rollback' && rec.revertedRev).map(rec => rec.revertedRev),
      );
      const wantedId = cleanText(args.id)?.toLowerCase();
      let candidate = null;
      for (let i = records.length - 1; i >= 0; i -= 1) {
        const rec = records[i];
        if (!rec || rec.action === 'rollback' || reverted.has(rec.rev)) continue;
        if (rec.section !== section) continue;
        if (wantedId && rec.id?.toLowerCase() !== wantedId && rec.supersedes?.toLowerCase() !== wantedId) {
          continue;
        }
        candidate = rec;
        break;
      }
      if (!candidate) {
        throw new Error(wantedId
          ? 'No hot-layer history found for id: ' + args.id
          : 'No hot-layer history available to rollback in section: ' + section);
      }
      targetPool = candidate.targetPool || section;
      const list = pools[targetPool];
      const currentIdx = candidate.after
        ? list.findIndex(row => row.id.toLowerCase() === candidate.after.id.toLowerCase())
        : -1;
      const beforeRollback = currentIdx >= 0 ? structuredClone(list[currentIdx]) : null;
      // Verify current state still matches the recorded revision before rolling back.
      if (candidate.after !== null && !isDeepStrictEqual(beforeRollback, candidate.after)) {
        throw new Error('Hot-layer entry changed since recorded revision; inspect before rolling back');
      }
      if (candidate.after === null && candidate.before !== null) {
        const existsNow = list.some(row => row.id.toLowerCase() === candidate.before.id.toLowerCase());
        if (existsNow) {
          throw new Error('Hot-layer entry changed since recorded revision; inspect before rolling back');
        }
      }
      if (candidate.before === null) {
        if (currentIdx < 0) throw new Error('Hot-layer entry already absent: ' + candidate.id);
        list.splice(currentIdx, 1);
        finalEntry = null;
        resultId = candidate.id;
      } else {
        const restored = structuredClone(candidate.before);
        if (currentIdx >= 0) {
          list.splice(currentIdx, 1, restored);
        } else {
          const dup = list.findIndex(row => row.id.toLowerCase() === restored.id.toLowerCase());
          if (dup >= 0) list.splice(dup, 1, restored);
          else list.push(restored);
        }
        finalEntry = restored;
        resultId = restored.id;
      }
      revertedRev = candidate.rev;
      resultAction = 'rolled_back';
      historyRecord = {
        rev: randomUUID(),
        at: new Date().toISOString(),
        action: 'rollback',
        revertedRev,
        section,
        targetPool,
        id: resultId,
        before: beforeRollback,
        after: finalEntry,
        ...(reason ? { reason } : {}),
      };
    } else {
      const supersedes = cleanText(args.supersedes);
      const explicitId = cleanText(args.id);

      if (supersedes) {
        const found = locateEntry(pools, section, supersedes);
        if (!found) throw new Error('Hot-layer entry to supersede not found: ' + supersedes);
        targetPool = found.pool;
        const before = structuredClone(found.entry);
        const nextId = explicitId ?? before.id;
        if (nextId.toLowerCase() !== before.id.toLowerCase()) {
          const collision = allIds.get(nextId.toLowerCase());
          if (collision) {
            throw new Error(`Hot-layer id "${nextId}" already exists in section "${collision.section}"`);
          }
        }
        const built = buildEntry(section, nextId, args, before, targetPool);
        if (isDeepStrictEqual(before, built)) {
          const tokens = estimateHotTokens(pools);
          return {
            scope: config.id ?? 'default',
            action: 'unchanged',
            section,
            id: before.id,
            entry: before,
            tokens,
            maxTokens,
            itemCount: pools.rules.length + pools.persona.length + pools.public.length,
            revision: null,
            effectiveFrom: 'next_session',
            injectedRefresh: false,
          };
        }
        pools[targetPool].splice(found.index, 1, built);
        resultAction = 'superseded';
        resultId = built.id;
        supersededId = before.id;
        finalEntry = built;
        historyRecord = {
          rev: randomUUID(),
          at: new Date().toISOString(),
          action: 'supersede',
          section,
          targetPool,
          id: built.id,
          supersedes: before.id,
          before,
          after: built,
          ...(reason ? { reason } : {}),
        };
      } else if (explicitId) {
        const found = locateEntry(pools, section, explicitId);
        if (found) {
          targetPool = found.pool;
          const before = structuredClone(found.entry);
          const built = buildEntry(section, before.id, args, before, targetPool);
          if (isDeepStrictEqual(before, built)) {
            const tokens = estimateHotTokens(pools);
            return {
              scope: config.id ?? 'default',
              action: 'unchanged',
              section,
              id: before.id,
              entry: before,
              tokens,
              maxTokens,
              itemCount: pools.rules.length + pools.persona.length + pools.public.length,
              revision: null,
              effectiveFrom: 'next_session',
              injectedRefresh: false,
            };
          }
          pools[targetPool].splice(found.index, 1, built);
          resultAction = 'updated';
          resultId = built.id;
          finalEntry = built;
          historyRecord = {
            rev: randomUUID(),
            at: new Date().toISOString(),
            action: 'update',
            section,
            targetPool,
            id: built.id,
            before,
            after: built,
            ...(reason ? { reason } : {}),
          };
        } else {
          const collision = allIds.get(explicitId.toLowerCase());
          if (collision) {
            throw new Error(`Hot-layer id "${explicitId}" already exists in section "${collision.section}"`);
          }
          const built = buildEntry(section, explicitId, args, null, targetPool);
          pools[targetPool].push(built);
          resultAction = 'created';
          resultId = built.id;
          finalEntry = built;
          historyRecord = {
            rev: randomUUID(),
            at: new Date().toISOString(),
            action: 'create',
            section,
            targetPool,
            id: built.id,
            before: null,
            after: built,
            ...(reason ? { reason } : {}),
          };
        }
      } else {
        const generatedId = generateNextId(section, allIds);
        const built = buildEntry(section, generatedId, args, null, targetPool);
        pools[targetPool].push(built);
        resultAction = 'created';
        resultId = built.id;
        finalEntry = built;
        historyRecord = {
          rev: randomUUID(),
          at: new Date().toISOString(),
          action: 'create',
          section,
          targetPool,
          id: built.id,
          before: null,
          after: built,
          ...(reason ? { reason } : {}),
        };
      }
    }

    const tokens = estimateHotTokens(pools);
    if (action !== 'remove' && tokens > maxTokens) {
      throw new Error(
        `Hot-layer token budget exceeded (${tokens} > ${maxTokens} tokens). Shorten the entry or remove/supersede existing entries first.`,
      );
    }

    const targetFile = loaded[targetPool].file;
    const beforeTargetBytes = loaded[targetPool].rawBytes;
    const nextTargetBytes = Buffer.from(JSON.stringify(pools[targetPool], null, 2) + '\n', 'utf8');
    if (historyRecord) {
      historyRecord.beforeHash = beforeTargetBytes ? sha256(beforeTargetBytes) : null;
      historyRecord.afterHash = sha256(nextTargetBytes);
    }
    const nextHistoryBytes = historyRecord
      ? Buffer.from(
        [...historyState.records, historyRecord].slice(-MAX_HISTORY_RECORDS).map(item => JSON.stringify(item)).join('\n') + '\n',
        'utf8',
      )
      : null;

    // Transactional write: if history append or companion init fails, CAS-rollback targetFile
    // so an error return NEVER leaves an undeclared mutated pool on disk.
    const written = [];
    try {
      replaceChecked(targetFile, beforeTargetBytes, nextTargetBytes);
      written.push({ file: targetFile, expected: beforeTargetBytes, next: nextTargetBytes });
      for (const requiredPool of ['rules', 'persona']) {
        if (requiredPool !== targetPool && !loaded[requiredPool].existed) {
          const emptyBuf = Buffer.from('[]\n', 'utf8');
          replaceChecked(loaded[requiredPool].file, null, emptyBuf);
          written.push({ file: loaded[requiredPool].file, expected: null, next: emptyBuf });
        }
      }
      if (nextHistoryBytes) {
        _testHooks?.beforeHistoryWrite?.();
        replaceChecked(historyState.file, historyState.rawBytes, nextHistoryBytes);
        written.push({ file: historyState.file, expected: historyState.rawBytes, next: nextHistoryBytes });
      }
    } catch (error) {
      for (const step of written.reverse()) {
        try { replaceChecked(step.file, step.next, step.expected); }
        catch { /* Best-effort CAS rollback */ }
      }
      throw error;
    }

    const itemCount = pools.rules.length + pools.persona.length + pools.public.length;
    return {
      scope: config.id ?? 'default',
      action: resultAction,
      section,
      id: resultId,
      ...(supersededId ? { supersedes: supersededId } : {}),
      ...(revertedRev ? { revertedRevision: revertedRev } : {}),
      entry: finalEntry,
      tokens,
      maxTokens,
      itemCount,
      revision: historyRecord?.rev ?? null,
      effectiveFrom: 'next_session',
      injectedRefresh: false,
    };
  });
}
