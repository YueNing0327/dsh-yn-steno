import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  existsSync, linkSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmdirSync, rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { getToolDefinitions, lookupHot, openRegistry, writeHotEntry } from '../index.mjs';

const sha = buf => createHash('sha256').update(buf).digest('hex');
const shaFile = file => sha(readFileSync(file));
const PUBLISH_HOT_SCRIPT = fileURLToPath(new URL('../../codex/plugins/steno/publish-hot.mjs', import.meta.url));

function makeFixture(t, {
  spaceOverrides = {},
  registryOverrides = {},
  nestedPools = false,
  persona = [{ id: 'U1', priority: 1, who: 'User', role: 'Author', taboo: 'Guessing', focus: 'Precision' }],
  rules = [{ id: 'R01', priority: 1, scene: 'General', constraint: 'Verify before claiming', anchor: '2026-12-20' }],
  publicRows,
} = {}) {
  const root = mkdtempSync(join(tmpdir(), 'steno-hot-write-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const dataDir = join(root, 'data');
  const hotDir = join(root, 'hot');
  const hotRoot = nestedPools ? join(hotDir, 'pools') : hotDir;
  const tokenFile = join(dataDir, 'control', 'instance-token');
  const cwd = join(root, 'workspace');
  for (const dir of [cwd, hotRoot, join(dataDir, 'control'), join(dataDir, 'memory')]) {
    mkdirSync(dir, { recursive: true });
  }
  writeFileSync(tokenFile, 'local-hot-write-token-0123456789abcdef');
  writeFileSync(join(hotRoot, 'persona.json'), JSON.stringify(persona, null, 2) + '\n');
  writeFileSync(join(hotRoot, 'rules.json'), JSON.stringify(rules, null, 2) + '\n');
  if (publicRows !== undefined) {
    writeFileSync(join(hotRoot, 'public.json'), JSON.stringify(publicRows, null, 2) + '\n');
  }
  if (nestedPools) {
    // Editable publisher source in parent directory must never be corrupted.
    writeFileSync(join(hotDir, 'public.json'), JSON.stringify({ source: true }) + '\n');
  }
  const file = join(root, 'registry.json');
  const calls = [];
  const state = { down: false };
  const doc = {
    spaces: [
      {
        id: 'alpha',
        managed: false,
        workspaceDirs: [cwd],
        dataDir,
        hotDir,
        tokenFile,
        endpoint: 'http://127.0.0.1:46701',
        ...spaceOverrides,
      },
    ],
    ...registryOverrides,
  };
  writeFileSync(file, JSON.stringify(doc, null, 2) + '\n');

  async function fetchImpl(url, options) {
    calls.push({ url, body: JSON.parse(options.body) });
    if (state.down) throw new Error('offline');
    return Response.json({ success: true, metadata: { health: { healthy: true } } });
  }

  const open = () => openRegistry(file, cwd, { fetchImpl });
  return { root, hotDir, hotRoot, dataDir, cwd, file, calls, state, open };
}

test('steno_hot_write creates rules/public/persona with shorthand, auto-ID, zero BOM, and disk-only receipt', async t => {
  const fx = makeFixture(t);
  const { call } = fx.open();

  // 1. Shorthand rule creation (omits id, priority, anchor, uses title + rule)
  const created = await call('steno_hot_write', {
    title: 'Windows Codex',
    rule: 'Never pass --sandbox read-only on Windows headless codex exec',
    reason: 'Avoid UAC 1223 hang',
  });
  assert.equal(created.isError, false, created.text);
  assert.equal(created.value.action, 'created');
  assert.equal(created.value.section, 'rules');
  assert.equal(created.value.id, 'R02');
  assert.equal(created.value.effectiveFrom, 'next_session');
  assert.equal(created.value.injectedRefresh, false);
  assert.equal(created.value.entry.scene, 'Windows Codex');
  assert.equal(created.value.entry.constraint, 'Never pass --sandbox read-only on Windows headless codex exec');
  assert.equal(created.value.entry.priority, 2);
  assert.match(created.value.entry.anchor, /^热层写入 \d{4}-\d{2}-\d{2}$/);

  // Zero BOM & no leftover temp/lock files
  const rawBytes = readFileSync(join(fx.hotRoot, 'rules.json'));
  assert.equal(rawBytes[0] === 0xef && rawBytes[1] === 0xbb && rawBytes[2] === 0xbf, false);
  const entries = readdirSync(fx.hotRoot);
  assert.equal(entries.some(name => name.endsWith('.tmp') || name.endsWith('.lock')), false);

  // Explicit lookupHot reads the persisted file cleanly
  const readBack = lookupHot(fx.hotDir, 'R02');
  assert.equal(readBack.rules.length, 1);
  assert.equal(readBack.rules[0].constraint, 'Never pass --sandbox read-only on Windows headless codex exec');

  // 2. Public entry creation
  const pubRes = await call('steno_hot_write', {
    section: 'public',
    title: 'Deployment',
    fact: 'Shared embedding listens on 127.0.0.1 only',
    related: ['U1', 'R02'],
  });
  assert.equal(pubRes.isError, false, pubRes.text);
  assert.equal(pubRes.value.id, 'P01');
  assert.equal(pubRes.value.entry.priority, 3);
  assert.deepEqual(pubRes.value.entry.related, ['U1', 'R02']);
  assert.equal(lookupHot(fx.hotDir, 'P01').public[0].fact, 'Shared embedding listens on 127.0.0.1 only');

  // 3. Persona entry creation with shorthand title
  const personaRes = await call('steno_hot_write', {
    section: 'persona',
    title: 'Reviewer',
    role: 'Auditor',
    taboo: 'Fabricating metrics',
    focus: 'Regression safety',
    priority: 1,
  });
  assert.equal(personaRes.isError, false, personaRes.text);
  assert.equal(personaRes.value.id, 'U2');
  assert.equal(lookupHot(fx.hotDir, 'Reviewer').persona[0].role, 'Auditor');
});

test('steno_hot_write supports in-place update, unchanged no-op, supersede, remove, and multi-step rollback', async t => {
  const fx = makeFixture(t);
  const { call } = fx.open();

  // Create R02
  const r2 = await call('steno_hot_write', {
    id: 'R02',
    priority: 1,
    scene: 'Build',
    constraint: 'Always run tests before commit',
    anchor: '2026-12-30',
  });
  assert.equal(r2.isError, false, r2.text);

  // Identical write returns unchanged without new revision
  const same = await call('steno_hot_write', {
    id: 'R02',
    priority: 1,
    scene: 'Build',
    constraint: 'Always run tests before commit',
    anchor: '2026-12-30',
  });
  assert.equal(same.isError, false);
  assert.equal(same.value.action, 'unchanged');
  assert.equal(same.value.revision, null);

  // Update in place preserves unspecified fields (scene, anchor, priority)
  const upd = await call('steno_hot_write', {
    id: 'R02',
    constraint: 'Always run full integration tests before commit',
  });
  assert.equal(upd.isError, false, upd.text);
  assert.equal(upd.value.action, 'updated');
  assert.equal(upd.value.entry.scene, 'Build');
  assert.equal(upd.value.entry.priority, 1);
  assert.equal(upd.value.entry.anchor, '2026-12-30');

  // Supersede R02 with new ID R05
  const sup = await call('steno_hot_write', {
    supersedes: 'R02',
    id: 'R05',
    constraint: 'Run full integration + pack checks before commit',
  });
  assert.equal(sup.isError, false, sup.text);
  assert.equal(sup.value.action, 'superseded');
  assert.equal(sup.value.id, 'R05');
  assert.equal(sup.value.supersedes, 'R02');
  assert.equal(lookupHot(fx.hotDir, 'R02').rules.length, 0);
  assert.equal(lookupHot(fx.hotDir, 'R05').rules[0].constraint, 'Run full integration + pack checks before commit');

  // Remove R05
  const rem = await call('steno_hot_write', { action: 'remove', id: 'R05', reason: 'Temporary pause' });
  assert.equal(rem.isError, false, rem.text);
  assert.equal(rem.value.action, 'removed');
  assert.equal(rem.value.entry, null);
  assert.equal(lookupHot(fx.hotDir, 'R05').rules.length, 0);

  // Rollback #1: restores removed R05
  const rb1 = await call('steno_hot_write', { action: 'rollback', id: 'R05' });
  assert.equal(rb1.isError, false, rb1.text);
  assert.equal(rb1.value.action, 'rolled_back');
  assert.equal(rb1.value.id, 'R05');
  assert.equal(lookupHot(fx.hotDir, 'R05').rules[0].constraint, 'Run full integration + pack checks before commit');

  // Rollback #2: steps back past supersede -> restores R02 and removes R05
  const rb2 = await call('steno_hot_write', { action: 'rollback', id: 'R05' });
  assert.equal(rb2.isError, false, rb2.text);
  assert.equal(rb2.value.id, 'R02');
  assert.equal(lookupHot(fx.hotDir, 'R05').rules.length, 0);
  assert.equal(lookupHot(fx.hotDir, 'R02').rules[0].constraint, 'Always run full integration tests before commit');

  // Rollback #3: steps back past update -> restores original R02 constraint
  const rb3 = await call('steno_hot_write', { action: 'rollback', id: 'R02' });
  assert.equal(rb3.isError, false, rb3.text);
  assert.equal(lookupHot(fx.hotDir, 'R02').rules[0].constraint, 'Always run tests before commit');

  // Rollback #4: steps back past create -> removes R02 completely
  const rb4 = await call('steno_hot_write', { action: 'rollback', id: 'R02' });
  assert.equal(rb4.isError, false, rb4.text);
  assert.equal(rb4.value.entry, null);
  assert.equal(lookupHot(fx.hotDir, 'R02').rules.length, 0);
});

test('steno_hot_write blocks credentials without false positives and enforces hotMaxTokens with remove recovery', async t => {
  const fx = makeFixture(t, { spaceOverrides: { hotMaxTokens: 256 } });
  const { call } = fx.open();
  const before = readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8');

  // Credential patterns must be rejected before disk write
  for (const secret of [
    'Use sk-1234567890abcdef1234567890 for OpenAI',
    'Token is ghp_1234567890abcdef1234567890',
    ['-----BEGIN', 'PRIVATE', 'KEY-----', 'abc'].join(' '), // Synthetic PEM marker, no key material.
    'password: super-secret-value',
    '密钥：abc123456',
    'Vertex key AQ.Ab8xxxxxxxxxxxxxxxxxxxxxxxxxx',
    'Google key AIzaSyD1234567890abcdefghijklmnopqrstuv',
    'https://admin:hunter2@internal.example.com/api',
  ]) {
    const res = await call('steno_hot_write', { scene: 'Sec', constraint: secret });
    assert.equal(res.isError, true, `Should block secret: ${secret}`);
    assert.match(res.text, /credential/i);
  }
  assert.equal(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'), before);

  // Normal rule discussing credential hygiene must NOT false-positive
  const safeRule = await call('steno_hot_write', {
    scene: 'Security Hygiene',
    constraint: '不要在配置文件或热层中硬编码 API key、密码或私钥',
  });
  assert.equal(safeRule.isError, false, safeRule.text);

  // Exceeding hotMaxTokens (256) returns clear actionable error and preserves file
  const beforeOver = readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8');
  const huge = await call('steno_hot_write', {
    scene: 'Huge Rule',
    constraint: '这是一条非常长的规则内容用来测试预算超限拦截功能。'.repeat(20),
  });
  assert.equal(huge.isError, true);
  assert.match(huge.text, /token budget exceeded/i);
  assert.match(huge.text, /256/);
  assert.equal(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'), beforeOver);

  // Even if disk was manually pushed over budget, action="remove" still succeeds to recover
  const bloated = JSON.parse(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'));
  bloated.push({
    id: 'R90',
    priority: 4,
    scene: 'Bloated',
    constraint: '超出预算的手动条目。'.repeat(30),
    anchor: 'manual',
  });
  writeFileSync(join(fx.hotRoot, 'rules.json'), JSON.stringify(bloated, null, 2) + '\n');
  const recovered = await call('steno_hot_write', { action: 'remove', id: 'R90' });
  assert.equal(recovered.isError, false, recovered.text);
  assert.equal(lookupHot(fx.hotDir, 'R90').rules.length, 0);
});

test('steno_hot_write preserves legacy publish-hot.mjs pools layout and compiled public facts', async t => {
  const fx = makeFixture(t, {
    nestedPools: true,
    rules: [
      { id: 'R01', priority: 1, scene: 'Base', constraint: 'Keep base rule', anchor: '2026-12-11' },
      {
        id: 'P02',
        priority: 3,
        scene: '公共记忆 · 协作约定',
        constraint: '原有公共事实',
        anchor: '关联画像 U1，软规矩 R01',
        related: ['U1', 'R01'],
      },
    ],
  });
  const { call } = fx.open();
  const parentBefore = readFileSync(join(fx.hotDir, 'public.json'), 'utf8');

  // Auto-generated public ID must skip existing compiled P02 -> P03
  const addedPub = await call('steno_hot_write', {
    section: 'public',
    fact: '新增独立公共记忆',
    related: ['U1'],
  });
  assert.equal(addedPub.isError, false, addedPub.text);
  assert.equal(addedPub.value.id, 'P03');

  // Parent publisher source file untouched
  assert.equal(readFileSync(join(fx.hotDir, 'public.json'), 'utf8'), parentBefore);

  // Updating compiled public fact P02 updates it inside pools/rules.json while preserving compiled shape
  const updatedCompiled = await call('steno_hot_write', {
    section: 'public',
    id: 'P02',
    fact: '更新后的公共事实',
  });
  assert.equal(updatedCompiled.isError, false, updatedCompiled.text);
  const rulesRaw = JSON.parse(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'));
  const p02 = rulesRaw.find(row => row.id === 'P02');
  assert.equal(p02.constraint, '更新后的公共事实');
  assert.deepEqual(p02.related, ['U1', 'R01']);
  assert.equal(p02.scene, '公共记忆 · 协作约定');
});

test('steno_hot_write enforces readOnly, hotDryRun, enableWriteTools, cross-section collisions, and hardlink guards', async t => {
  // 1. hotDryRun blocks write
  const dryFx = makeFixture(t, { spaceOverrides: { hotDryRun: true } });
  const dryRes = await dryFx.open().call('steno_hot_write', { scene: 'Dry', constraint: 'Should fail' });
  assert.equal(dryRes.isError, true);
  assert.match(dryRes.text, /hotDryRun/i);

  // 2. readOnly blocks write without calling backend
  const roFx = makeFixture(t, { spaceOverrides: { readOnly: true } });
  const roRes = await roFx.open().call('steno_hot_write', { scene: 'RO', constraint: 'Should fail' });
  assert.equal(roRes.isError, true);
  assert.match(roRes.text, /read-only|disabled/i);
  assert.equal(roFx.calls.length, 0);

  // 3. enableWriteTools=false hides steno_hot_write from tool definitions
  const roTools = getToolDefinitions({ enableWriteTools: false });
  assert.equal(roTools.some(tool => tool.name === 'steno_hot_write'), false);
  assert.equal(roTools.some(tool => tool.name === 'steno_hot'), true);
  const noHotTools = getToolDefinitions({ enableHotTool: false });
  assert.equal(noHotTools.some(tool => tool.name === 'steno_hot_write'), false);

  // 4. Cross-section ID collision rejected
  const fx = makeFixture(t);
  const { call } = fx.open();
  const collide = await call('steno_hot_write', {
    section: 'rules',
    id: 'U1',
    scene: 'Clash',
    constraint: 'Cannot reuse persona ID',
  });
  assert.equal(collide.isError, true);
  assert.match(collide.text, /already exists in section/i);

  // 5. Hard-linked rules.json rejected before write
  const decoy = join(fx.root, 'decoy.json');
  linkSync(join(fx.hotRoot, 'rules.json'), decoy);
  await assert.rejects(
    () => writeHotEntry(
      { scene: 'Link', constraint: 'Blocked' },
      { config: { id: 'alpha', hotDir: fx.hotDir, hotEnabled: true, enableHotTool: true, enableWriteTools: true } },
    ),
    /link/i,
  );
  rmSync(decoy);
});

test('P0-1: steno_hot and steno_hot_write work completely offline when HTTP backend is unreachable', async t => {
  const fx = makeFixture(t);
  fx.state.down = true;
  const { call } = fx.open();

  const writeRes = await call('steno_hot_write', {
    title: 'Offline Rule',
    rule: 'Hot-layer writes must succeed on local disk while backend is offline',
  });
  assert.equal(writeRes.isError, false, writeRes.text);
  assert.equal(writeRes.value.id, 'R02');
  assert.equal(writeRes.value.effectiveFrom, 'next_session');
  assert.equal(writeRes.value.injectedRefresh, false);

  const readRes = await call('steno_hot', { query: 'R02' });
  assert.equal(readRes.isError, false, readRes.text);
  assert.equal(readRes.value.rules[0].constraint, 'Hot-layer writes must succeed on local disk while backend is offline');
  assert.equal(fx.calls.length, 0, 'Offline local-disk hot operations must make zero HTTP requests');
});

test('P0-2: publisher-managed shared pool protects release.json, propagates to sibling spaces, passes publish-hot --check, and rolls back on fault', async t => {
  const root = mkdtempSync(join(tmpdir(), 'steno-pub-managed-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  const contentDir = join(root, 'content');
  const originalDir = join(contentDir, 'original-20261218');
  const poolsDir = join(contentDir, 'pools');
  const dataDragon = join(root, 'data-dragon');
  const dataGemini = join(root, 'data-gemini');
  const cwdDragon = join(root, 'ws-dragon');
  const cwdGemini = join(root, 'ws-gemini');
  const tokDragon = join(dataDragon, 'control', 'instance-token');
  const tokGemini = join(dataGemini, 'control', 'instance-token');
  for (const d of [
    originalDir, poolsDir, cwdDragon, cwdGemini,
    dirname(tokDragon), join(dataDragon, 'memory'),
    dirname(tokGemini), join(dataGemini, 'memory'),
  ]) mkdirSync(d, { recursive: true });
  writeFileSync(tokDragon, 'dragon-token-0123456789abcdef0123456789');
  writeFileSync(tokGemini, 'gemini-token-fedcba9876543210fedcba9876');

  const origPersona = [{ id: 'U1', priority: 1, who: 'User', role: 'Owner', taboo: 'None', focus: 'Quality' }];
  const origRules = [{ id: 'R31', priority: 1, scene: 'Base', constraint: 'Protected original rule', anchor: '2026-12-18' }];
  const addPersona = { id: 'G1', priority: 2, who: 'Assistant', role: 'Helper', taboo: 'Guessing', focus: 'Facts' };
  const livePersona = [...origPersona, addPersona];
  const liveRules = [...origRules];

  const writeJson = (p, v) => writeFileSync(p, JSON.stringify(v, null, 2) + '\n');
  writeJson(join(originalDir, 'persona.json'), origPersona);
  writeJson(join(originalDir, 'rules.json'), origRules);
  writeJson(join(poolsDir, 'persona.json'), livePersona);
  writeJson(join(poolsDir, 'rules.json'), liveRules);
  writeJson(join(poolsDir, 'public.json'), []);

  const mapFile = join(root, 'map.json');
  writeJson(mapFile, { nodes: [] });
  const budgetModule = join(root, 'budget.mjs');
  writeFileSync(budgetModule, [
    "import { readFileSync } from 'node:fs';",
    "import { join } from 'node:path';",
    'export function packPools(dir) {',
    "  const included = ['rules', 'persona'].flatMap(k => JSON.parse(readFileSync(join(dir, k + '.json'), 'utf8')));",
    '  const text = JSON.stringify(included);',
    '  const tokens = Math.ceil(text.length / 2);',
    '  return { tokens, included, skipped: [], text };',
    '}',
  ].join('\n'));

  const baseline = ['persona', 'rules'].map(k => shaFile(join(originalDir, k + '.json')));
  const liveHashes = ['persona', 'rules'].map(k => shaFile(join(poolsDir, k + '.json')));
  writeJson(join(contentDir, 'public.json'), {
    profile: origPersona[0],
    additional: addPersona,
    rules: {},
    additionalRules: [],
    public: [],
  });
  writeJson(join(contentDir, 'release.json'), {
    mode: '--publish',
    tokens: 50,
    count: livePersona.length + liveRules.length,
    hashes: liveHashes,
    sha256: sha(JSON.stringify([...liveRules, ...livePersona])),
  });

  const registryFile = join(root, 'registry.json');
  const registryDoc = {
    spaces: [
      { id: 'dragon', managed: false, workspaceDirs: [cwdDragon], dataDir: dataDragon, hotDir: poolsDir, tokenFile: tokDragon, endpoint: 'http://127.0.0.1:46801', sharedHotDir: true },
      { id: 'gemini', managed: false, workspaceDirs: [cwdGemini], dataDir: dataGemini, hotDir: poolsDir, tokenFile: tokGemini, endpoint: 'http://127.0.0.1:46802', sharedHotDir: true },
    ],
    codex: {
      spaces: {
        dragon: {
          allowExternalSave: false,
          hotPublisher: {
            originalDir,
            baseline,
            mapFile,
            budgetModule,
            budgetSHA256: shaFile(budgetModule),
          },
        },
      },
    },
  };
  writeJson(registryFile, registryDoc);

  // Open as sibling space `gemini` (NOT `dragon`) with backend completely offline!
  const fetchOffline = async () => { throw new Error('ECONNREFUSED'); };
  const geminiReg = openRegistry(registryFile, cwdGemini, { fetchImpl: fetchOffline });
  assert.ok(geminiReg.owner.hotPublisher, 'Sibling space sharing hotDir must inherit hotPublisher policy');

  // 1. Add R32 & R33 through gemini steno_hot_write while offline
  const r32 = await geminiReg.call('steno_hot_write', {
    id: 'R32',
    priority: 1,
    scene: 'Windows Codex',
    constraint: 'Never pass --sandbox override on headless Windows codex exec',
    anchor: '2026-12-31',
  });
  assert.equal(r32.isError, false, r32.text);
  assert.equal(r32.value.publisherManaged, true);
  assert.equal(r32.value.id, 'R32');
  assert.equal(r32.value.effectiveFrom, 'next_session');
  assert.equal(r32.value.injectedRefresh, false);

  const r33 = await geminiReg.call('steno_hot_write', {
    priority: 1,
    title: 'Parallelism',
    rule: 'Run independent pipelines in parallel by default',
    anchor: '2026-12-31',
  });
  assert.equal(r33.isError, false, r33.text);
  assert.equal(r33.value.id, 'R33');

  // Verify official publish-hot.mjs --check PASSES 100% after steno_hot_write!
  const runPublishCheck = () => execFileSync(
    process.execPath,
    [PUBLISH_HOT_SCRIPT, '--check', sha(JSON.stringify(registryDoc)), shaFile(join(contentDir, 'public.json'))],
    { cwd: cwdDragon, windowsHide: true, stdio: 'pipe', env: { ...process.env, STENO_REGISTRY: registryFile } },
  );
  runPublishCheck();

  // 2. Updating an additionalRule (R32) succeeds and publish-hot.mjs --check still passes!
  const updR32 = await geminiReg.call('steno_hot_write', {
    id: 'R32',
    constraint: 'Use codex.cmd exec --skip-git-repo-check - without --sandbox on Windows',
  });
  assert.equal(updR32.isError, false, updR32.text);
  assert.equal(updR32.value.action, 'updated');
  runPublishCheck();

  // Snapshot all 4 publisher files for invariant checks
  const snap = () => ['public.json', 'release.json', 'pools/persona.json', 'pools/rules.json'].map(f => shaFile(join(contentDir, f)));
  const beforeDenied = snap();

  // 3. Protected base rule R31, unsupported sections, unsupported actions MUST fail closed with 0 file changes
  for (const badArgs of [
    { id: 'R31', constraint: 'Try to tamper protected base rule' },
    { supersedes: 'R31', constraint: 'Try to supersede protected base rule' },
    { section: 'persona', title: 'X', role: 'Y' },
    { section: 'public', fact: 'Try raw public write' },
    { action: 'remove', id: 'R32' },
    { action: 'rollback', id: 'R32' },
  ]) {
    const res = await geminiReg.call('steno_hot_write', badArgs);
    assert.equal(res.isError, true, `Should reject on publisher-managed pool: ${JSON.stringify(badArgs)}`);
  }
  assert.deepEqual(snap(), beforeDenied);

  // 4. Unified .set-rule.lock contention fails safely without removing the existing lock
  const lockDir = join(contentDir, '.set-rule.lock');
  mkdirSync(lockDir);
  try {
    const locked = await geminiReg.call('steno_hot_write', { title: 'Locked', rule: 'Must wait and fail safely' });
    assert.equal(locked.isError, true);
    assert.match(locked.text, /locked/i);
    assert.equal(existsSync(lockDir), true, 'Must not delete another holder lock');
  } finally {
    rmdirSync(lockDir);
  }
  assert.deepEqual(snap(), beforeDenied);

  // 5. Mid-commit fault rolls back public.json AND pools/rules.json byte-for-byte
  await assert.rejects(
    () => writeHotEntry(
      { title: 'Faulty', rule: 'Trigger rollback before receipt' },
      {
        config: geminiReg.owner,
        _testHooks: { beforeReceiptReplace: () => { throw new Error('simulated receipt failure'); } },
      },
    ),
    /simulated receipt failure/,
  );
  assert.deepEqual(snap(), beforeDenied);
  runPublishCheck();

  // 6. Defensive detection: raw caller WITHOUT hotPublisher config MUST fail closed on publisher-managed dir
  await assert.rejects(
    () => writeHotEntry(
      { title: 'Raw Bypass', rule: 'Must be refused without hotPublisher policy' },
      { config: { id: 'dsh-raw', hotDir: poolsDir, hotEnabled: true, enableHotTool: true, enableWriteTools: true } },
    ),
    /publisher-managed/i,
  );
  assert.deepEqual(snap(), beforeDenied);

  // 7. Corrupted release.json hash fails closed before touching disk
  const goodRelease = readFileSync(join(contentDir, 'release.json'));
  writeJson(join(contentDir, 'release.json'), { ...JSON.parse(goodRelease.toString()), hashes: ['0'.repeat(64), '0'.repeat(64)] });
  const badHash = await geminiReg.call('steno_hot_write', { title: 'Drift', rule: 'Must reject drifted release' });
  assert.equal(badHash.isError, true);
  assert.match(badHash.text, /release\.json hash mismatch/i);
  writeFileSync(join(contentDir, 'release.json'), goodRelease);
  assert.deepEqual(snap(), beforeDenied);
});

test('P0-3: standalone history write failure rolls back pool file atomically and rollback detects external drift', async t => {
  const fx = makeFixture(t);
  const cfg = { id: 'alpha', hotDir: fx.hotDir, hotEnabled: true, enableHotTool: true, enableWriteTools: true };
  const beforeRules = readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8');

  // Inject failure right before history write -> rules.json MUST be rolled back byte-for-byte
  await assert.rejects(
    () => writeHotEntry(
      { title: 'Atomic Test', rule: 'Must roll back if history append fails' },
      { config: cfg, _testHooks: { beforeHistoryWrite: () => { throw new Error('disk full on history'); } } },
    ),
    /disk full on history/,
  );
  assert.equal(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'), beforeRules);
  assert.equal(existsSync(join(fx.hotRoot, '.steno-hot-history.jsonl')), false);

  // Succeed normally, then externally mutate R02 on disk -> rollback refuses to clobber external edit
  const created = await writeHotEntry({ id: 'R02', title: 'Normal', rule: 'Initial value' }, { config: cfg });
  assert.equal(created.action, 'created');
  const rows = JSON.parse(readFileSync(join(fx.hotRoot, 'rules.json'), 'utf8'));
  rows.find(r => r.id === 'R02').constraint = 'Externally edited constraint';
  writeFileSync(join(fx.hotRoot, 'rules.json'), JSON.stringify(rows, null, 2) + '\n');

  await assert.rejects(
    () => writeHotEntry({ action: 'rollback', id: 'R02' }, { config: cfg }),
    /changed since recorded revision/i,
  );
  assert.equal(lookupHot(fx.hotDir, 'R02').rules[0].constraint, 'Externally edited constraint');
});
