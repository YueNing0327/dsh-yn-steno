import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { isAbsolute, join } from 'node:path';
import core from './core.mjs';

export const WRITE_REVIEW_EVERY = 12;
const EVERY = WRITE_REVIEW_EVERY;
const digest = text => createHash('sha256').update(text).digest('hex');
const stop = new Set('的 了 是 在 和 中 我 你 他 她 好 the a an of to is are and or in on for with this that'.split(' '));

// HarnMem's weighted SimHash (title:description:body = 3:2:1). No model calls.
function simhash(fields) {
  const counts = new Map();
  for (const [field, weight] of fields) {
    const add = word => { if (!stop.has(word)) counts.set(word, (counts.get(word) ?? 0) + weight); };
    for (const word of field.normalize('NFKC').toLowerCase().match(/[一-鿿]+|[a-z0-9_]+/g) ?? []) {
      if (!/[一-鿿]/.test(word)) { if (word.length > 1 || /^\d+$/.test(word)) add(word); continue; }
      add(word[0]);
      if (word.length > 1) add(word.at(-1));
      for (let i = 1; i < word.length; i++) add(word.slice(i - 1, i + 1));
    }
  }
  const bits = new Int32Array(64);
  for (const [word, weight] of counts) {
    let hash = 0xcbf29ce484222325n;
    for (let i = 0; i < word.length; i++) hash = BigInt.asUintN(64, (hash ^ BigInt(word.charCodeAt(i))) * 0x100000001b3n);
    for (let i = 0; i < 64; i++, hash >>= 1n) bits[i] += hash & 1n ? weight : -weight;
  }
  return bits.reduceRight((out, bit) => (out << 1n) | BigInt(bit > 0), 0n);
}

function candidate(args, receipt) {
  // Do not inspect historical records, tagged private/revoked notes, or revisions.
  const meta = args.metadata ?? {};
  if (Object.keys(meta).some(key => key !== 'type') || typeof (meta.type ?? '') !== 'string') return null;
  const title = args.title ?? args.name, description = args.description ?? '', body = args.summary ?? args.content;
  const text = [title, description, body].join(' ').normalize('NFKC').trim().toLowerCase().replace(/\s+/g, ' ');
  if (text.length < 12 || text.length > 8192 || core.containsCredential(text) || /隐私|敏感|机密|保密|私密|密码|身份证|sensitive|confidential|private/.test(text)) return null;
  const grams = new Set();
  for (let i = 0; i + 2 < text.length; i++) grams.add(text.slice(i, i + 3));
  return { id: receipt.sha256, group: JSON.stringify([receipt.path.split('/').slice(0, -1), meta.type]),
    hash: simhash([[title, 3], [description, 2], [body, 1]]), grams };
}

function suggest(batch) {
  const pairs = [];
  for (let i = 0; i < batch.length; i++) {
    const a = batch[i];
    for (const b of batch.slice(i + 1)) {
      if (a.group !== b.group || a.id === b.id) continue;
      let delta = a.hash ^ b.hash;
      for (let n = 0; n < 3 && delta; n++) delta &= delta - 1n;
      if (delta) continue;
      let common = 0;
      for (const gram of a.grams) if (b.grams.has(gram)) common++;
      const score = common / (a.grams.size + b.grams.size - common);
      if (score >= 0.82) pairs.push({ first: a.id, second: b.id, similarity: +score.toFixed(4) });
    }
  }
  return pairs;
}

// Per-session windows. Only anonymous references to verified write receipts leave RAM.
export function createWriteReview(ctx, registry) {
  const states = new WeakMap();
  let closed = false;
  const warn = () => ctx.logger?.warn?.('Steno: local duplicate review skipped');
  const release = ctx.on('session/event', (session, event) => {
    const state = states.get(session);
    if (closed || event?.type !== 'turn/end' || !state || state.pending.length < EVERY) return;
    const { space, pending } = state;
    const windows = pending.splice(0, pending.length - pending.length % EVERY);
    setImmediate(() => {
      try {
        if (closed || registry.route(session) !== space || registry.get(space.id) !== space || space.readOnly || !space.enableWriteTools) return;
        space.assertAvailable?.();
        for (let i = 0; i < windows.length; i += EVERY) {
          const batch = windows.slice(i, i + EVERY).filter(Boolean);
          const pairs = suggest(batch);
          if (!pairs.length) continue;
          const json = JSON.stringify({ version: 1, action: 'review-only', compared: batch.length, pairs }) + '\n';
          const file = core.direct(join(space.dataDir, 'control', 'steno-review-' + digest(json) + '.json'));
          try { writeFileSync(file, json, { flag: 'wx', mode: 0o600 }); }
          catch (error) { if (error.code !== 'EEXIST') throw error; }
        }
      } catch { warn(); }
    });
  });
  return {
    observe(session, space, args, receipt) {
      try {
        if (closed || !session || !isAbsolute(space.dataDir) || space.readOnly || !space.enableWriteTools ||
            receipt?.scope !== space.id || receipt.created !== true || receipt.verified !== true ||
            receipt.acknowledged !== true || !/^[a-f0-9]{64}$/.test(receipt.sha256)) return;
        let state = states.get(session);
        if (state?.space !== space) { state = { space, pending: [] }; states.set(session, state); }
        state.pending.push(candidate(args, receipt));
      } catch { warn(); }
    },
    dispose() { closed = true; if (typeof release === 'function') release(); },
  };
}
