import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';

import { selectReasoningControls } from '../plugins/dsh-steno-plugin/package/lib/host-model.mjs';
import { CONFIG_JSON_SCHEMA } from '../plugins/dsh-steno-plugin/package/lib/schema.mjs';
import { planSpaces } from '../plugins/dsh-steno-plugin/package/lib/space-plan.mjs';
import { createWriteReview, WRITE_REVIEW_EVERY } from '../plugins/dsh-steno-plugin/package/lib/write-review.mjs';

test('selectReasoningControls never pins background extraction to the lowest/off tier', () => {
  const full = { reasoning: { efforts: [{ id: 'off' }, { id: 'low' }, { id: 'medium' }, { id: 'high' }] } };
  assert.deepEqual(selectReasoningControls({}, full), { reasoningEffort: 'medium' });
  assert.deepEqual(selectReasoningControls({ reasoningEffort: 'off' }, full), { reasoningEffort: 'medium' });
  assert.deepEqual(selectReasoningControls({ reasoningEffort: 'high' }, full), { reasoningEffort: 'high' });

  const binary = { reasoning: { efforts: [{ id: 'off' }, { id: 'on' }] } };
  assert.deepEqual(selectReasoningControls({}, binary), { reasoningEffort: 'on' });

  const lowMedHigh = { reasoning: { efforts: [{ id: 'low' }, { id: 'medium' }, { id: 'high' }] } };
  assert.deepEqual(selectReasoningControls({}, lowMedHigh), { reasoningEffort: 'medium' });
  assert.deepEqual(selectReasoningControls({ reasoningEffort: 'low' }, lowMedHigh), { reasoningEffort: 'medium' });

  const offLow = { reasoning: { efforts: [{ id: 'off' }, { id: 'low' }] } };
  assert.deepEqual(selectReasoningControls({}, offLow), { reasoningEffort: 'low' });

  const single = { reasoning: { efforts: [{ id: 'off' }] } };
  assert.deepEqual(selectReasoningControls({ temperature: 0.2 }, single), { temperature: 0.2 });
  assert.deepEqual(selectReasoningControls({}, {}), {});
});

test('autoMemoryInterval defaults to 4 across schema and space planner', async (t) => {
  assert.equal(CONFIG_JSON_SCHEMA.properties.autoMemoryInterval.default, 4);
  assert.equal(CONFIG_JSON_SCHEMA.properties.spaces.items.properties.autoMemoryInterval.default, 4);
  const dir = mkdtempSync(join(tmpdir(), 'steno-interval-4-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const spaces = await planSpaces(
    { workspaceDir: dir },
    { HOME: dir, USERPROFILE: dir },
    { rootDir: dir },
  );
  assert.equal(spaces[0].autoMemoryInterval, 4);
});

test('write-review triggers mechanical duplicate review every 12 writes (not 25)', async (t) => {
  assert.equal(WRITE_REVIEW_EVERY, 12);
  const dir = mkdtempSync(join(tmpdir(), 'steno-review-12-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const controlDir = join(dir, 'control');
  mkdirSync(controlDir, { recursive: true });

  const listeners = new Map();
  const ctx = {
    on(event, fn) {
      listeners.set(event, fn);
      return () => listeners.delete(event);
    },
    logger: { warn: () => {} },
  };
  const space = {
    id: 'default',
    dataDir: dir,
    readOnly: false,
    enableWriteTools: true,
    assertAvailable: () => {},
  };
  const session = { id: 'sess-12' };
  const registry = {
    route: () => space,
    get: (id) => (id === 'default' ? space : undefined),
  };

  const review = createWriteReview(ctx, registry);
  t.after(() => review.dispose());

  const emitWrite = (idx, title, summary) => {
    const sha256 = createHash('sha256').update(`rec-${idx}-${title}`).digest('hex');
    review.observe(
      session,
      space,
      { title, summary, metadata: { type: 'preference' } },
      { scope: 'default', created: true, verified: true, acknowledged: true, sha256, path: `digest/n-${idx}.md` },
    );
  };

  // Emit 11 writes including a near-duplicate pair -> must NOT trigger yet.
  emitWrite(1, '代码风格偏好', '所有新模块一律优先使用 TypeScript 严格模式并且保持零警告。');
  emitWrite(2, '代码风格偏好', '所有新模块一律优先使用 TypeScript 严格模式并且保持零警告。');
  for (let i = 3; i <= 11; i++) {
    emitWrite(i, `独立事项编号${i}号`, `这是完全不同主题的长期项目记录内容编号为 ${i * 1009}。`);
  }
  listeners.get('session/event')(session, { type: 'turn/end' });
  await setImmediate();
  assert.equal(readdirSync(controlDir).filter((f) => f.startsWith('steno-review-')).length, 0);

  // 12th write -> triggers mechanical duplicate review and emits review-only suggestion JSON!
  emitWrite(12, '第十二条独立事项', '第十二条用于凑满窗口触发机械查重检查的独立长期记录。');
  listeners.get('session/event')(session, { type: 'turn/end' });
  await setImmediate();
  const files = readdirSync(controlDir).filter((f) => f.startsWith('steno-review-'));
  assert.equal(files.length, 1);
  const report = JSON.parse(readFileSync(join(controlDir, files[0]), 'utf8'));
  assert.equal(report.action, 'review-only');
  assert.equal(report.compared, 12);
  assert.equal(report.pairs.length, 1);
});
