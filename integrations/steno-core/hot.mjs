import { randomUUID } from 'node:crypto';
import {
  closeSync, existsSync, fsyncSync, lstatSync, openSync, readFileSync, renameSync, unlinkSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { DEFAULT_HOT_MAX_TOKENS } from './config.mjs';
import { acquireLease } from './lease.mjs';
import { direct, verifyHotDirectory } from './space-plan.mjs';
import { containsCredential } from './write.mjs';

const HOT_HISTORY_FILE = '.steno-hot-history.jsonl';
const HOT_LOCK_FILE = '.steno-hot.lock';
const MAX_HISTORY_RECORDS = 200;
const EXTRA_CREDENTIAL_RE = /\b(?:AIza[0-9A-Za-z_-]{30,}|AQ\.Ab8[\w.-]{20,})\b/;
const CONTROL_CHAR_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\p{Cs}]/u;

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

function readPoolForWrite(root, key) {
  const file = direct(join(root, key + '.json'));
  const info = lstatSync(file, { throwIfNoEntry: false });
  if (!info) return { file, rows: [], existed: false };
  if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid hot-layer file: ' + key + '.json');
  const parsed = JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
  const rows = key === 'public' && parsed && !Array.isArray(parsed) && Array.isArray(parsed.public)
    ? parsed.public
    : parsed;
  if (!Array.isArray(rows) || rows.some(row => !row || typeof row.id !== 'string' || !row.id.trim())) {
    throw new Error('Invalid published ' + key);
  }
  return { file, rows, existed: true };
}

function writeFileAtomic(file, content) {
  direct(file);
  const existing = lstatSync(file, { throwIfNoEntry: false });
  if (existing && (!existing.isFile() || existing.nlink !== 1)) {
    throw new Error('Invalid hot-layer file target');
  }
  const temp = file + '.' + randomUUID() + '.tmp';
  const fd = openSync(temp, 'wx', 0o600);
  try {
    try {
      writeFileSync(fd, content, 'utf8');
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(temp, file);
  } finally {
    if (existsSync(temp)) unlinkSync(temp);
  }
}

function readHistory(root) {
  const file = direct(join(root, HOT_HISTORY_FILE));
  const info = lstatSync(file, { throwIfNoEntry: false });
  if (!info) return { file, records: [] };
  if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid hot-layer history file');
  const raw = readFileSync(file, 'utf8').replace(/^\uFEFF/, '').trim();
  if (!raw) return { file, records: [] };
  const records = [];
  for (const line of raw.split(/\r?\n/)) {
    if (!line.trim()) continue;
    records.push(JSON.parse(line));
  }
  return { file, records };
}

function appendHistory(root, record) {
  const { file, records } = readHistory(root);
  const next = [...records, record].slice(-MAX_HISTORY_RECORDS);
  writeFileAtomic(file, next.map(item => JSON.stringify(item)).join('\n') + '\n');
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
  // section === 'public': check public.json first, then compiled-public entries in rules.json.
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
  // section === 'public' in public.json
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
export function writeHotEntry(args = {}, { config } = {}) {
  if (!config?.hotDir || config.hotEnabled === false || config.enableHotTool === false) {
    throw new Error('Steno hot-layer is not configured or disabled');
  }
  if (config.enableWriteTools === false || config.readOnly === true) {
    throw new Error('Steno hot-layer write is disabled (read-only)');
  }
  if (config.hotDryRun === true) {
    throw new Error('Steno hot-layer write is disabled when hotDryRun is enabled');
  }

  validateInputValues(args);
  verifyHotDirectory({ hotDir: config.hotDir });
  const root = direct(resolveHotRoot(config.hotDir));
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
      const { records } = readHistory(root);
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
      // action === 'upsert'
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
    writeFileAtomic(targetFile, JSON.stringify(pools[targetPool], null, 2) + '\n');
    for (const requiredPool of ['rules', 'persona']) {
      if (requiredPool !== targetPool && !loaded[requiredPool].existed) {
        writeFileAtomic(loaded[requiredPool].file, '[]\n');
      }
    }
    if (historyRecord) appendHistory(root, historyRecord);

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
