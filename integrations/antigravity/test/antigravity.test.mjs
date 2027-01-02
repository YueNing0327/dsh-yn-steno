import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import {
  existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync,
} from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { buildAntigravityPlugin, formatHookCommand } from '../build.mjs';
import {
  formatHotContext, handleEvent, resolveHookConfig, resolveHookWorkspace, runHook,
} from '../plugin/hooks/inject.mjs';
import { resolveServerWorkspace } from '../plugin/server.mjs';

const convA = '11111111-1111-4111-8111-111111111111';
const convB = '22222222-2222-4222-8222-222222222222';
const convC = '33333333-3333-4333-8333-333333333333';
const writeJson = (path, value) => writeFileSync(path, JSON.stringify(value, null, 2) + '\n');

function tempDir(t) {
  const root = mkdtempSync(join(tmpdir(), 'steno-agy-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  return root;
}

async function createFixture(t, {
  healthy = true,
  rootAgentsOnly = true,
  registryOverrides = {},
  spaceOverrides = {},
  persona = [
    { id: 'U1', who: 'User', role: 'Author', focus: 'Memory', taboo: 'Never send email' },
    { id: 'A1', who: 'Assistant', taboo: 'Never guess' },
  ],
  rules = [
    { id: 'R01', priority: 1, scene: 'General', constraint: 'Verify before claiming', anchor: '2026-12-27' },
  ],
  publicFacts = [
    { id: 'P01', priority: 3, scene: 'Public', constraint: 'Shared fact', related: ['U1', 'R01'] },
  ],
} = {}) {
  const root = tempDir(t);
  const wsAlpha = join(root, '中文 workspace alpha');
  const wsBeta = join(root, 'workspace beta');
  const wsUnbound = join(root, 'unbound project');
  const homeDir = join(root, 'fake-home');
  const stateDir = join(root, 'plugin-data');
  const dataAlpha = join(root, 'data-alpha');
  const dataBeta = join(root, 'data-beta');
  const hotAlpha = join(root, 'hot-alpha', 'pools');
  const hotBeta = join(root, 'hot-beta', 'pools');
  const tokenAlphaFile = join(dataAlpha, 'control', 'instance-token');
  const tokenBetaFile = join(dataBeta, 'control', 'instance-token');
  const registryFile = join(root, 'steno', 'registry.json');

  for (const dir of [
    wsAlpha, wsBeta, wsUnbound, homeDir, stateDir,
    dirname(tokenAlphaFile), join(dataAlpha, 'memory'), hotAlpha,
    dirname(tokenBetaFile), join(dataBeta, 'memory'), hotBeta,
    dirname(registryFile),
  ]) {
    mkdirSync(dir, { recursive: true });
  }

  const tokenAlpha = randomBytes(32).toString('hex');
  const tokenBeta = randomBytes(32).toString('hex');
  writeFileSync(tokenAlphaFile, tokenAlpha + '\n');
  writeFileSync(tokenBetaFile, tokenBeta + '\n');

  writeJson(join(hotAlpha, 'persona.json'), persona);
  writeJson(join(hotAlpha, 'rules.json'), [...rules, ...publicFacts]);
  writeJson(join(hotBeta, 'persona.json'), [{ id: 'U2', who: 'BetaUser' }]);
  writeJson(join(hotBeta, 'rules.json'), [{ id: 'R99', scene: 'Beta', constraint: 'Beta rule' }]);

  let isHealthy = healthy;
  const requests = [];

  async function startBackend(expectedToken, tag) {
    const server = createServer(async (req, res) => {
      assert.equal(req.headers['x-reme-api-token'], expectedToken);
      let body = '';
      for await (const chunk of req) body += chunk;
      requests.push({ tag, url: req.url, body: body ? JSON.parse(body) : null });
      if (!isHealthy) {
        res.statusCode = 503;
        res.end(JSON.stringify({ success: false, error: 'backend unavailable' }));
        return;
      }
      res.end(JSON.stringify({ success: true, metadata: { health: { healthy: true } } }));
    });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    t.after(() => new Promise(resolve => server.close(resolve)));
    return 'http://127.0.0.1:' + server.address().port;
  }

  const endpointAlpha = await startBackend(tokenAlpha, 'alpha');
  const endpointBeta = await startBackend(tokenBeta, 'beta');

  const registry = {
    spaces: [
      {
        id: 'alpha',
        managed: false,
        workspaceDirs: [wsAlpha],
        dataDir: dataAlpha,
        hotDir: hotAlpha,
        tokenFile: tokenAlphaFile,
        endpoint: endpointAlpha,
        ...spaceOverrides,
      },
      {
        id: 'beta',
        managed: false,
        workspaceDirs: [wsBeta],
        dataDir: dataBeta,
        hotDir: hotBeta,
        tokenFile: tokenBetaFile,
        endpoint: endpointBeta,
      },
    ],
    rootAgentsOnly,
    ...registryOverrides,
  };
  writeJson(registryFile, registry);

  return {
    root,
    wsAlpha,
    wsBeta,
    wsUnbound,
    homeDir,
    stateDir,
    hotAlpha,
    hotBeta,
    registryFile,
    registry,
    requests,
    setHealthy(value) {
      isHealthy = value;
    },
  };
}

function runShellCommand(command, { cwd, env, stdinJson }) {
  return new Promise((resolve, reject) => {
    const shell = process.platform === 'win32' ? 'cmd.exe' : '/bin/sh';
    const args = process.platform === 'win32' ? ['/d', '/s', '/c', command] : ['-c', command];
    const child = spawn(shell, args, { cwd, env, windowsHide: true });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
    child.on('error', reject);
    child.on('close', status => resolve({ status, stdout, stderr }));
    child.stdin.end(JSON.stringify(stdinJson));
  });
}

test('SessionStart injects once per conversation and never re-injects on subsequent turns', async t => {
  const fx = await createFixture(t);
  const env = {
    STENO_REGISTRY: fx.registryFile,
    PLUGIN_DATA: fx.stateDir,
    STENO_ENABLE_LEGACY_REME_ALIAS: '0',
  };

  // 1. SessionStart injects once with strict protojson schema.
  const startOut = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convA,
    rootConversationId: convA,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });

  assert.deepEqual(Object.keys(startOut), ['injectSteps']);
  assert.equal(startOut.injectSteps.length, 1);
  assert.deepEqual(Object.keys(startOut.injectSteps[0]), ['systemMessage']);
  const injected = startOut.injectSteps[0].systemMessage.systemMessage;
  assert.match(injected, /Steno：以下为背景和软偏好/);
  assert.match(injected, /steno_write/);
  assert.match(injected, /U1 User Author Memory 避免：Never send email/);
  assert.match(injected, /A1 Assistant 避免：Never guess/);
  assert.match(injected, /R01 General Verify before claiming/);
  assert.match(injected, /P01 Shared fact U1,R01/);
  // Local-disk hot reads do not require a network round-trip to the backend.
  assert.equal(fx.requests.length, 0);

  const savedState = JSON.parse(readFileSync(join(fx.stateDir, 'steno-hooks', convA + '.json'), 'utf8'));
  assert.equal(savedState.injected, true);
  assert.equal(typeof savedState.binding, 'string');

  // 2. Duplicate SessionStart for the same conversation does not re-inject or hit backend.
  const dupStart = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convA,
    rootConversationId: convA,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.deepEqual(dupStart, {});
  assert.equal(fx.requests.length, 0);

  // 3. Follow-up invocationNum > 0 short-circuits with zero backend calls.
  const followUp = await runHook({
    hookEventName: 'PreInvocation',
    invocationNum: 1,
    initialNumSteps: 4,
    conversationId: convA,
    rootConversationId: convA,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.deepEqual(followUp, {});
  assert.equal(fx.requests.length, 0);

  // 4. Subsequent 25 turns of PreInvocation(invocationNum=0) never re-inject or call backend.
  for (let turn = 1; turn <= 25; turn += 1) {
    const out = await runHook({
      hookEventName: 'PreInvocation',
      invocationNum: 0,
      initialNumSteps: turn * 10,
      conversationId: convA,
      rootConversationId: convA,
      cwd: fx.wsAlpha,
      workspacePaths: [fx.wsAlpha],
    }, { env, homeDir: fx.homeDir });
    assert.deepEqual(out, {}, `Turn ${turn} should not re-inject`);
  }
  assert.equal(fx.requests.length, 0);
});

test('PreInvocation self-heals once when SessionStart failed on transient local pool error or was missed', async t => {
  const fx = await createFixture(t, { healthy: false });
  const env = { STENO_REGISTRY: fx.registryFile, PLUGIN_DATA: fx.stateDir };

  // Corrupt rules.json temporarily so SessionStart fails open and does not persist state.
  const rulesPath = join(fx.hotAlpha, 'rules.json');
  const originalRules = readFileSync(rulesPath, 'utf8');
  writeFileSync(rulesPath, '{corrupted');

  const failedStart = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convB,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.deepEqual(failedStart, {});
  assert.equal(existsSync(join(fx.stateDir, 'steno-hooks', convB + '.json')), false);

  // Pool recovers while backend is STILL offline: first PreInvocation(invocationNum=0) self-heals once.
  writeFileSync(rulesPath, originalRules);
  const healed = await runHook({
    hookEventName: 'PreInvocation',
    invocationNum: 0,
    initialNumSteps: 1,
    conversationId: convB,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.match(healed.injectSteps?.[0]?.systemMessage?.systemMessage ?? '', /R01/);
  assert.equal(fx.requests.length, 0);

  // Once self-healed, all later PreInvocation turns stay silent with zero backend calls.
  for (let turn = 2; turn <= 15; turn += 1) {
    const later = await runHook({
      hookEventName: 'PreInvocation',
      invocationNum: 0,
      initialNumSteps: turn * 5,
      conversationId: convB,
      cwd: fx.wsAlpha,
      workspacePaths: [fx.wsAlpha],
    }, { env, homeDir: fx.homeDir });
    assert.deepEqual(later, {});
  }
  assert.equal(fx.requests.length, 0);
});

test('subagent gating, workspace disambiguation, binding lock, and dry-run isolation', async t => {
  const fx = await createFixture(t);
  const env = {
    STENO_REGISTRY: fx.registryFile,
    STENO_ANTIGRAVITY_DEFAULT_WORKSPACE: fx.wsAlpha,
    PLUGIN_DATA: fx.stateDir,
  };

  // Subagent events are skipped when rootAgentsOnly is true.
  for (const sub of [
    { rootConversationId: convA, conversationId: convB },
    { parentConversationId: convA, conversationId: convB },
    { isSubagent: true, conversationId: convB },
    { agent_id: 'sub-1', conversationId: convB },
  ]) {
    const out = await runHook({
      hookEventName: 'SessionStart',
      cwd: fx.wsAlpha,
      workspacePaths: [fx.wsAlpha],
      ...sub,
    }, { env, homeDir: fx.homeDir });
    assert.deepEqual(out, {});
  }

  // Invalid conversationId is rejected.
  assert.deepEqual(await runHook({
    hookEventName: 'SessionStart',
    conversationId: '../escape',
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir }), {});

  // Unbound explicit workspace does NOT fall back to defaultWorkspace.
  assert.equal(resolveHookWorkspace({
    event: { cwd: fx.wsUnbound, workspacePaths: [fx.wsUnbound] },
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
    homeDir: fx.homeDir,
  }), null);

  // Ambiguous multi-space workspacePaths without bound cwd fails closed.
  assert.equal(resolveHookWorkspace({
    event: { cwd: fx.homeDir, workspacePaths: [fx.wsAlpha, fx.wsBeta] },
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
    homeDir: fx.homeDir,
  }), null);

  // Bound cwd disambiguates a multi-workspace window.
  assert.equal(resolveHookWorkspace({
    event: { cwd: fx.wsBeta, workspacePaths: [fx.wsAlpha, fx.wsBeta] },
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
    homeDir: fx.homeDir,
  }), fx.wsBeta);

  // Unbound cwd (e.g. homeDir) with single bound workspacePaths resolves to that workspace.
  assert.equal(resolveHookWorkspace({
    event: { cwd: fx.homeDir, workspacePaths: [fx.wsBeta] },
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
    homeDir: fx.homeDir,
  }), fx.wsBeta);

  // Empty workspace conversation honors operator-pinned defaultWorkspace.
  assert.equal(resolveHookWorkspace({
    event: { cwd: fx.homeDir, workspacePaths: [] },
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
    homeDir: fx.homeDir,
  }), fx.wsAlpha);

  // Mid-conversation binding change fails closed instead of switching spaces.
  const first = await handleEvent({
    hookEventName: 'SessionStart',
    conversationId: convC,
  }, {
    stateDir: fx.stateDir,
    binding: 'binding-v1',
    render: async () => 'initial hot context',
  });
  assert.equal(first.injectSteps?.[0]?.systemMessage?.systemMessage, 'initial hot context');

  const changedBinding = await handleEvent({
    hookEventName: 'PreInvocation',
    invocationNum: 0,
    initialNumSteps: 5,
    conversationId: convC,
  }, {
    stateDir: fx.stateDir,
    binding: 'binding-v2',
    render: async () => 'switched hot context',
  });
  assert.deepEqual(changedBinding, {});

  // hotDryRun disables injection completely.
  const dryFx = await createFixture(t, { registryOverrides: { hotDryRun: true } });
  const dryOut = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convA,
    cwd: dryFx.wsAlpha,
    workspacePaths: [dryFx.wsAlpha],
  }, { env: { STENO_REGISTRY: dryFx.registryFile, PLUGIN_DATA: dryFx.stateDir }, homeDir: dryFx.homeDir });
  assert.deepEqual(dryOut, {});
  assert.equal(dryFx.requests.length, 0);

  // hotEnabled: false disables injection completely.
  const disabledFx = await createFixture(t, { registryOverrides: { hotEnabled: false } });
  const disabledOut = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convA,
    cwd: disabledFx.wsAlpha,
    workspacePaths: [disabledFx.wsAlpha],
  }, { env: { STENO_REGISTRY: disabledFx.registryFile, PLUGIN_DATA: disabledFx.stateDir }, homeDir: disabledFx.homeDir });
  assert.deepEqual(disabledOut, {});
  assert.equal(disabledFx.requests.length, 0);

  // When operator explicitly sets rootAgentsOnly: false, subagents may receive hot layer.
  const subAllowedFx = await createFixture(t, { rootAgentsOnly: false });
  const subAllowedOut = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convB,
    rootConversationId: convA,
    cwd: subAllowedFx.wsAlpha,
    workspacePaths: [subAllowedFx.wsAlpha],
  }, { env: { STENO_REGISTRY: subAllowedFx.registryFile, PLUGIN_DATA: subAllowedFx.stateDir }, homeDir: subAllowedFx.homeDir });
  assert.match(subAllowedOut.injectSteps?.[0]?.systemMessage?.systemMessage ?? '', /R01/);

  // Empty hot pool emits empty string (no boilerplate injection).
  assert.equal(formatHotContext({ persona: [], rules: [], public: [] }), '');
});

test('built plugin has root hooks.json, self-contained core, shell hook execution, and working stdio MCP', async t => {
  const fx = await createFixture(t);
  const dest = join(tempDir(t), 'steno');

  buildAntigravityPlugin(dest, {
    nodePath: process.execPath,
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
  });

  // Fail closed on existing destination.
  assert.throws(() => buildAntigravityPlugin(dest));

  // Verify Antigravity native plugin layout (hooks.json MUST be at plugin root).
  for (const rel of ['plugin.json', 'mcp_config.json', 'hooks.json', 'server.mjs', 'runtime.mjs', 'hooks/inject.mjs', 'core/index.mjs']) {
    assert.ok(existsSync(join(dest, rel)), `Missing ${rel}`);
  }

  const hooksDoc = JSON.parse(readFileSync(join(dest, 'hooks.json'), 'utf8'));
  assert.deepEqual(Object.keys(hooksDoc), ['steno-hot-layer']);
  assert.equal(hooksDoc['steno-hot-layer'].enabled, true);
  assert.deepEqual(Object.keys(hooksDoc['steno-hot-layer']).sort(), ['PreInvocation', 'SessionStart', 'enabled']);
  assert.equal(hooksDoc['steno-hot-layer'].Stop, undefined);

  // Verify hook inherits STENO_REGISTRY from sibling mcp_config.json when absent from OS env.
  const resolved = resolveHookConfig({ env: { PLUGIN_DATA: fx.stateDir }, pluginRoot: dest, homeDir: fx.homeDir });
  assert.equal(resolved.registryFile, fx.registryFile);
  assert.equal(resolved.defaultWorkspace, fx.wsAlpha);
  assert.equal(resolved.legacy, false);

  // Execute the EXACT hooks.json command via the platform shell (cmd /c on Windows, sh -c on Unix)
  // with cwd = plugin root and WITHOUT STENO_REGISTRY in process env (matching Antigravity runtime).
  const hookCommand = hooksDoc['steno-hot-layer'].SessionStart[0].command;
  const cleanEnv = { ...process.env, PLUGIN_ROOT: dest, PLUGIN_DATA: fx.stateDir };
  delete cleanEnv.STENO_REGISTRY;
  delete cleanEnv.STENO_ANTIGRAVITY_DEFAULT_WORKSPACE;
  delete cleanEnv.STENO_ENABLE_LEGACY_REME_ALIAS;

  const shellResult = await runShellCommand(hookCommand, {
    cwd: dest,
    env: cleanEnv,
    stdinJson: {
      hookEventName: 'SessionStart',
      conversationId: convA,
      rootConversationId: convA,
      cwd: fx.wsAlpha,
      workspacePaths: [fx.wsAlpha],
    },
  });
  assert.equal(shellResult.status, 0, shellResult.stderr);
  const parsed = JSON.parse(shellResult.stdout);
  assert.match(parsed.injectSteps?.[0]?.systemMessage?.systemMessage ?? '', /R01 General Verify before claiming/);

  // Malformed stdin fails open with {} and exit 0.
  const badRun = spawnSync(process.execPath, [join(dest, 'hooks/inject.mjs')], {
    cwd: dest,
    windowsHide: true,
    input: '{bad json',
    encoding: 'utf8',
    timeout: 5000,
    env: cleanEnv,
  });
  assert.equal(badRun.status, 0);
  assert.equal(badRun.stdout, '{}');

  // Verify server workspace fallback logic and packaged stdio MCP endpoint.
  assert.equal(
    resolveServerWorkspace({ file: fx.registryFile, cwd: fx.wsBeta, fallback: fx.wsAlpha, homeDir: fx.homeDir }),
    fx.wsBeta,
  );
  assert.equal(
    resolveServerWorkspace({ file: fx.registryFile, cwd: fx.wsUnbound, fallback: fx.wsAlpha, homeDir: fx.homeDir }),
    fx.wsAlpha,
  );

  for (const legacy of [false, true]) {
    const legacyDest = join(tempDir(t), 'steno-' + legacy);
    buildAntigravityPlugin(legacyDest, {
      nodePath: process.execPath,
      registryFile: fx.registryFile,
      defaultWorkspace: fx.wsAlpha,
      legacy,
    });
    const mcp = JSON.parse(readFileSync(join(legacyDest, 'mcp_config.json'), 'utf8'));
    const prefix = legacy ? 'reme_' : 'steno_';
    assert.ok(mcp.mcpServers.steno.tools[prefix + 'search']?.eager);
    assert.ok(mcp.mcpServers.steno.tools[prefix + 'hot_write']?.eager);

    const input = ['initialize', 'tools/list', 'tools/call'].map((method, id) => JSON.stringify({
      jsonrpc: '2.0', id, method, params: { name: prefix + 'hot', arguments: {} },
    })).join('\n') + '\n';
    const child = spawn(process.execPath, [join(legacyDest, 'server.mjs')], {
      cwd: fx.wsAlpha,
      windowsHide: true,
      env: { ...process.env, ...mcp.mcpServers.steno.env },
    });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
    child.stdin.end(input);
    const [status] = await once(child, 'close');
    assert.equal(status, 0, stderr);
    const [init, list, hotRes] = stdout.trimEnd().split('\n').map(line => JSON.parse(line).result);
    assert.equal(init.serverInfo.name, 'Steno');
    assert.equal(list.tools.length, 7);
    assert.ok(list.tools.every(tool => tool.name.startsWith(prefix)));
    assert.equal(hotRes.isError, false);
    const hotValue = JSON.parse(hotRes.content[0].text);
    assert.equal(hotValue.rules[0].id, 'R01');
  }
});

test('steno_hot_write persists atomically without refreshing current conversation injection; next conversation picks it up', async t => {
  const fx = await createFixture(t);
  const dest = join(tempDir(t), 'steno-hot-write-e2e');
  buildAntigravityPlugin(dest, {
    nodePath: process.execPath,
    registryFile: fx.registryFile,
    defaultWorkspace: fx.wsAlpha,
  });
  const env = {
    STENO_REGISTRY: fx.registryFile,
    PLUGIN_DATA: fx.stateDir,
    STENO_ENABLE_LEGACY_REME_ALIAS: '0',
  };

  // 1. Existing conversation convA injects initial hot layer once.
  const firstStart = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convA,
    rootConversationId: convA,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.match(firstStart.injectSteps?.[0]?.systemMessage?.systemMessage ?? '', /R01 General Verify before claiming/);
  assert.doesNotMatch(firstStart.injectSteps?.[0]?.systemMessage?.systemMessage ?? '', /R02/);

  // 2. Call steno_hot_write over packaged stdio MCP to persist a new rule to disk.
  const mcp = JSON.parse(readFileSync(join(dest, 'mcp_config.json'), 'utf8'));
  const rpcInput = [
    { jsonrpc: '2.0', id: 0, method: 'initialize', params: {} },
    {
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'steno_hot_write',
        arguments: { title: 'Headless', rule: 'Do not pass sandbox override on Windows' },
      },
    },
  ].map(msg => JSON.stringify(msg)).join('\n') + '\n';
  const child = spawn(process.execPath, [join(dest, 'server.mjs')], {
    cwd: fx.wsAlpha,
    windowsHide: true,
    env: { ...process.env, ...mcp.mcpServers.steno.env },
  });
  let stdout = '';
  let stderr = '';
  child.stdout.setEncoding('utf8').on('data', chunk => { stdout += chunk; });
  child.stderr.setEncoding('utf8').on('data', chunk => { stderr += chunk; });
  child.stdin.end(rpcInput);
  const [status] = await once(child, 'close');
  assert.equal(status, 0, stderr);
  const [, writeResp] = stdout.trimEnd().split('\n').map(line => JSON.parse(line).result);
  assert.equal(writeResp.isError, false);
  const writeValue = JSON.parse(writeResp.content[0].text);
  assert.equal(writeValue.action, 'created');
  assert.equal(writeValue.id, 'R02');
  assert.equal(writeValue.effectiveFrom, 'next_session');
  assert.equal(writeValue.injectedRefresh, false);

  // 3. Existing conversation convA MUST NOT re-inject on subsequent turns (KV/prefix cache preserved).
  const sameConvNextTurn = await runHook({
    hookEventName: 'PreInvocation',
    invocationNum: 0,
    initialNumSteps: 12,
    conversationId: convA,
    rootConversationId: convA,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  assert.deepEqual(sameConvNextTurn, {});

  // 4. Brand-new conversation convB naturally picks up the newly persisted R02 rule on SessionStart.
  const nextConvStart = await runHook({
    hookEventName: 'SessionStart',
    conversationId: convB,
    rootConversationId: convB,
    cwd: fx.wsAlpha,
    workspacePaths: [fx.wsAlpha],
  }, { env, homeDir: fx.homeDir });
  const injectedB = nextConvStart.injectSteps?.[0]?.systemMessage?.systemMessage ?? '';
  assert.match(injectedB, /R01 General Verify before claiming/);
  assert.match(injectedB, /R02 Headless Do not pass sandbox override on Windows/);
});

test('formatHookCommand handles spaces safely and rejects shell metacharacters', () => {
  assert.equal(formatHookCommand('node', './hooks/inject.mjs'), 'node ./hooks/inject.mjs');
  assert.equal(
    formatHookCommand('C:/Tools/node/node.exe', './hooks/inject.mjs'),
    'C:/Tools/node/node.exe ./hooks/inject.mjs',
  );
  assert.equal(
    formatHookCommand('C:\\Program Files\\nodejs\\node.exe', './hooks/inject.mjs'),
    '"C:\\Program Files\\nodejs\\node.exe" ./hooks/inject.mjs',
  );
  for (const bad of ['', 'node & calc', 'node; rm -rf /', 'node"bad', 'node$(id)']) {
    assert.throws(() => formatHookCommand(bad, './hooks/inject.mjs'));
  }
});
