/**
 * Comprehensive isolated merge verification suite for `repo/integrations/dsh`
 * and `repo/integrations/dsh-memory-panel` (zero external dependencies).
 *
 * Run:
 *   node --test tests/direct-panel-merge.test.mjs
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm, unlink, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import * as rootPlugin from '../index.mjs';
import {
  createGatewayLogic as createPanelGateway,
  READ_JOBS,
  REMOTE_METHODS,
  version as panelVersion,
} from '../plugins/dsh-memory-panel/package/lib/index.js';
import {
  createRebuildGatewayLogic,
  mountRebuildGateway,
  REBUILD_REMOTE_METHODS,
  REBUILD_SERVICE_NAME,
} from '../plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const DSH_ROOT = resolve(HERE, '..');
const STANDALONE_PANEL_ROOT = resolve(DSH_ROOT, '../dsh-memory-panel');
const UNIFIED_CLIENT_PATH = join(DSH_ROOT, 'client.js');
const NESTED_CLIENT_PATH = join(DSH_ROOT, 'plugins/dsh-memory-panel/package/lib/client.js');
const STANDALONE_CLIENT_PATH = join(STANDALONE_PANEL_ROOT, 'lib/client.js');

/* ----------------------------------------------------- mini React harness */

function createMiniReact() {
  const roots = new Map();
  let currentComponent = null;

  function flattenChildren(items, out = []) {
    for (const item of items) {
      if (item == null || item === false || item === true) continue;
      if (Array.isArray(item)) flattenChildren(item, out);
      else out.push(item);
    }
    return out;
  }

  function createElement(type, props, ...children) {
    const cleanProps = props ? { ...props } : {};
    const flat = flattenChildren(children);
    if (flat.length === 1) cleanProps.children = flat[0];
    else if (flat.length > 1) cleanProps.children = flat;
    return { $$el: true, type, props: cleanProps, children: flat };
  }

  function nextHook(init) {
    const comp = currentComponent;
    const idx = comp.hookIdx++;
    if (!(idx in comp.hooks)) comp.hooks[idx] = init();
    return comp.hooks[idx];
  }

  function depsChanged(prev, next) {
    if (!prev || !next) return true;
    if (prev.length !== next.length) return true;
    for (let i = 0; i < prev.length; i += 1) {
      if (!Object.is(prev[i], next[i])) return true;
    }
    return false;
  }

  const React = {
    createElement,
    Fragment: Symbol.for('mini.fragment'),
    useState(initial) {
      const comp = currentComponent;
      const hook = nextHook(() => ({
        value: typeof initial === 'function' ? initial() : initial,
        set: (next) => {
          const val = typeof next === 'function' ? next(hook.value) : next;
          if (!Object.is(val, hook.value)) {
            hook.value = val;
            comp.root.scheduleRender();
          }
        },
      }));
      return [hook.value, hook.set];
    },
    useRef(initial) {
      return nextHook(() => ({ current: initial }));
    },
    useMemo(fn, deps) {
      const hook = nextHook(() => ({ deps: null, value: undefined, init: false }));
      if (!hook.init || depsChanged(hook.deps, deps)) {
        hook.value = fn();
        hook.deps = deps ? deps.slice() : null;
        hook.init = true;
      }
      return hook.value;
    },
    useCallback(fn, deps) {
      return React.useMemo(() => fn, deps);
    },
    useEffect(fn, deps) {
      const comp = currentComponent;
      const hook = nextHook(() => ({ deps: null, cleanup: null, hasRun: false }));
      if (!hook.hasRun || depsChanged(hook.deps, deps)) {
        comp.pendingEffects.push({ hook, fn, deps: deps ? deps.slice() : null });
      }
    },
    useLayoutEffect(fn, deps) {
      return React.useEffect(fn, deps);
    },
    useSyncExternalStore(subscribe, getSnapshot) {
      const comp = currentComponent;
      const snap = getSnapshot();
      const hook = nextHook(() => ({ sub: null, unsub: null, snap }));
      hook.snap = snap;
      if (hook.sub !== subscribe) {
        if (typeof hook.unsub === 'function') hook.unsub();
        hook.sub = subscribe;
        hook.unsub = subscribe(() => {
          const next = getSnapshot();
          if (!Object.is(next, hook.snap)) {
            hook.snap = next;
            comp.root.scheduleRender();
          }
        });
        comp.syncCleanups.push(() => {
          if (typeof hook.unsub === 'function') hook.unsub();
          hook.unsub = null;
          hook.sub = null;
        });
      }
      return snap;
    },
  };

  function mount(Component, initialProps = {}) {
    const instances = new Map();
    let props = initialProps;
    let tree = null;
    let unmounted = false;
    let renderDepth = 0;

    const root = {
      scheduleRender() {
        if (unmounted) return;
        renderNow();
      },
    };

    function renderNode(node, pathKey, liveKeys) {
      if (node == null || typeof node === 'boolean') return null;
      if (typeof node === 'string' || typeof node === 'number') return String(node);
      if (Array.isArray(node)) {
        return node.map((child, i) => renderNode(child, `${pathKey}.${i}`, liveKeys)).filter((x) => x !== null);
      }
      if (!node.$$el) return String(node);
      if (node.type === React.Fragment) {
        return node.children.map((child, i) => renderNode(child, `${pathKey}.f${i}`, liveKeys)).filter((x) => x !== null);
      }
      if (typeof node.type === 'function') {
        const keyPart = node.props && node.props.key != null ? `k:${String(node.props.key)}` : pathKey;
        const instKey = `${keyPart}@${node.type.name || 'anon'}`;
        liveKeys.add(instKey);
        let comp = instances.get(instKey);
        if (!comp) {
          comp = { root, hooks: [], hookIdx: 0, pendingEffects: [], syncCleanups: [] };
          instances.set(instKey, comp);
        }
        comp.hookIdx = 0;
        comp.pendingEffects = [];
        const prev = currentComponent;
        currentComponent = comp;
        let rendered;
        try {
          rendered = node.type(node.props || {});
        } finally {
          currentComponent = prev;
        }
        return renderNode(rendered, instKey, liveKeys);
      }
      const renderedChildren = [];
      node.children.forEach((child, i) => {
        const out = renderNode(child, `${pathKey}.${i}`, liveKeys);
        if (Array.isArray(out)) renderedChildren.push(...out);
        else if (out !== null) renderedChildren.push(out);
      });
      return { tag: node.type, props: node.props || {}, children: renderedChildren };
    }

    function flushEffects(liveKeys) {
      for (const [k, comp] of Array.from(instances.entries())) {
        if (!liveKeys.has(k)) {
          for (const h of comp.hooks) {
            if (h && typeof h.cleanup === 'function') {
              try { h.cleanup(); } catch { /* ignore */ }
            }
          }
          for (const clean of comp.syncCleanups) {
            try { clean(); } catch { /* ignore */ }
          }
          instances.delete(k);
        }
      }
      for (const k of liveKeys) {
        const comp = instances.get(k);
        if (!comp || !comp.pendingEffects.length) continue;
        const queue = comp.pendingEffects.slice();
        comp.pendingEffects = [];
        for (const item of queue) {
          if (typeof item.hook.cleanup === 'function') {
            try { item.hook.cleanup(); } catch { /* ignore */ }
          }
          item.hook.deps = item.deps;
          item.hook.hasRun = true;
          const res = item.fn();
          item.hook.cleanup = typeof res === 'function' ? res : null;
        }
      }
    }

    function renderNow() {
      if (unmounted) return;
      renderDepth += 1;
      if (renderDepth > 30) throw new Error('MiniReact render loop');
      try {
        const liveKeys = new Set();
        tree = renderNode(createElement(Component, props), 'root', liveKeys);
        flushEffects(liveKeys);
      } finally {
        renderDepth -= 1;
      }
    }

    renderNow();
    const handle = {
      getTree: () => tree,
      rerender(nextProps) {
        props = nextProps;
        renderNow();
      },
      unmount() {
        unmounted = true;
        flushEffects(new Set());
        roots.delete(handle);
      },
    };
    roots.set(handle, true);
    return handle;
  }

  return { React, mount };
}

function findAllNodes(node, predicate, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (Array.isArray(node)) {
    for (const item of node) findAllNodes(item, predicate, out);
    return out;
  }
  if (node.tag && predicate(node)) out.push(node);
  if (Array.isArray(node.children)) {
    for (const child of node.children) findAllNodes(child, predicate, out);
  }
  return out;
}

function findNode(node, predicate) {
  return findAllNodes(node, predicate)[0] || null;
}

function textContentOf(node) {
  if (node == null) return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(textContentOf).join('');
  if (Array.isArray(node.children)) return node.children.map(textContentOf).join('');
  return '';
}

function allLabelsOf(node) {
  const nodes = findAllNodes(node, () => true);
  return nodes.flatMap((n) => [n.props.title, n.props['aria-label'], n.props['data-tooltip']].filter(Boolean));
}

function loadClientBundle(clientPath, React, storageObj = null) {
  const code = readFileSync(clientPath, 'utf8');
  let registered = null;
  const storageMap = new Map();
  const localStorage = storageObj || {
    getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
    setItem: (k, v) => { storageMap.set(k, String(v)); },
    removeItem: (k) => { storageMap.delete(k); },
  };
  const listeners = new Map();
  const sandbox = {
    window: {
      __ModuleLoader__: { load: (m) => { registered = m; } },
      addEventListener: (ev, fn) => {
        if (!listeners.has(ev)) listeners.set(ev, new Set());
        listeners.get(ev).add(fn);
      },
      removeEventListener: (ev, fn) => listeners.get(ev)?.delete(fn),
    },
    localStorage,
    AbortController,
    DOMException,
    setTimeout,
    clearTimeout,
    console,
    URL,
  };
  vm.runInNewContext(code, sandbox, { filename: clientPath });
  assert.ok(registered && typeof registered.factory === 'function', `Failed to load ${clientPath}`);
  const mod = registered.factory((id) => {
    if (id === 'react') return React;
    throw new Error('Unexpected require: ' + id);
  });
  return { registered, mod, storageMap };
}

function observable(initial) {
  const listeners = new Set();
  let value = initial;
  return {
    listeners,
    list: {
      getSnapshot: () => value,
      subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    },
    change(next) { value = next; for (const listener of listeners) listener(); },
  };
}

async function waitFor(predicate, timeoutMs = 5000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error('Timed out waiting for condition');
}

async function generateNotes(rootDir, count, prefix = 'note') {
  const buckets = ['digest', 'daily/2026-12-27', 'digest/direct/2026-12-27', 'topics/arch'];
  for (const b of buckets) await mkdir(join(rootDir, b), { recursive: true });
  const paths = [];
  const baseTime = Date.now() - count * 1000;
  for (let i = 0; i < count; i += 1) {
    const b = buckets[i % buckets.length];
    const rel = `${b}/${prefix}-${String(i).padStart(4, '0')}.md`;
    const full = join(rootDir, rel);
    const content = [
      '---',
      `name: ${prefix}-${i}`,
      `description: 合成主题${i}：${prefix}记录摘要`,
      `memory_tags: [tag_${i % 6}, ${prefix}]`,
      '---',
      `# 合成标题 ${prefix}-${i}`,
      '',
      `正文内容 ${prefix}-${i}，链接 [[${prefix}-${(i + 1) % count}]]。`,
    ].join('\n');
    await writeFile(full, content, 'utf8');
    const t = new Date(baseTime + i * 1000);
    await utimes(full, t, t);
    paths.push(rel);
  }
  return paths;
}

async function createHotFixture(hotDir) {
  await mkdir(join(hotDir, 'pools'), { recursive: true });
  await writeFile(join(hotDir, 'pools/persona.json'), JSON.stringify([{ id: 'P1', who: 'user', text: 'Direct' }]), 'utf8');
  await writeFile(join(hotDir, 'pools/rules.json'), JSON.stringify([{ id: 'R1', scene: 'dev', constraint: 'No BOM' }]), 'utf8');
  await writeFile(join(hotDir, 'public.json'), JSON.stringify({ public: [{ id: 'PUB1', title: 'Direct', constraint: 'Keep raw' }] }), 'utf8');
  await writeFile(join(hotDir, 'release.json'), JSON.stringify({ count: 3 }), 'utf8');
}

async function listMarkdownRecursive(rootDir, rel = '', out = []) {
  if (!existsSync(rootDir)) return out;
  const entries = await readdir(rootDir, { withFileTypes: true });
  for (const entry of entries) {
    const nextRel = rel ? `${rel}/${entry.name}` : entry.name;
    const full = join(rootDir, entry.name);
    if (entry.isDirectory()) await listMarkdownRecursive(full, nextRel, out);
    else if (/\.(md|markdown|txt|ya?ml)$/i.test(entry.name)) out.push(nextRel);
  }
  return out;
}

function createDiskBackedSpace(def) {
  const revokedFiles = new Set();
  const metrics = { byJob: {} };
  const space = {
    id: def.id,
    name: def.name || def.id,
    endpoint: def.endpoint || 'http://127.0.0.1:43100',
    dataDir: def.dataDir || '',
    memoryDir: def.memoryDir || '',
    root: def.root || '',
    hotDir: def.hotDir || '',
    managed: def.managed !== false,
    legacy: Boolean(def.legacy),
    signature: def.signature || `sig-${def.id}`,
    workspaceDirs: def.workspaceDirs || [],
    enableWriteTools: def.enableWriteTools !== false,
    readOnly: Boolean(def.readOnly),
    llmConfigured: def.llmConfigured !== false,
    backend: def.managed !== false ? { llmConfigured: def.llmConfigured !== false } : undefined,
    revoked: false,
    paused: false,
    starting: false,
    fault: '',
    unreachable: false,
    assertAvailable() {
      if (this.revoked || this.fault || this.unreachable) throw new Error('unavailable');
    },
    async check() {
      this.assertAvailable();
    },
    checkHot() {},
    _revokedFiles: revokedFiles,
    _metrics: metrics,
    client: {
      async request(job, payload) {
        metrics.byJob[job] = (metrics.byJob[job] || 0) + 1;
        if (def.customHandler) {
          const handled = await def.customHandler(job, payload, space);
          if (handled !== undefined) return handled;
        }
        const memRoot = def.diskRoot;
        if (job === 'list') {
          const all = memRoot ? await listMarkdownRecursive(memRoot) : [];
          const items = all.filter((p) => !revokedFiles.has(p));
          return { ok: true, status: 200, answer: '', metadata: { items }, error: '' };
        }
        if (job === 'load') {
          const p = payload?.path;
          if (!p || revokedFiles.has(p) || !memRoot || !existsSync(join(memRoot, p))) {
            return { ok: false, status: 404, answer: '', metadata: {}, error: 'not found' };
          }
          const content = await readFile(join(memRoot, p), 'utf8');
          const st = statSync(join(memRoot, p));
          return {
            ok: true,
            status: 200,
            answer: content,
            metadata: { path: p, mtime: st.mtime.toISOString(), size: st.size },
            error: '',
          };
        }
        if (job === 'search') {
          return { ok: true, status: 200, answer: 'ok', metadata: { results: [], counts: { keyword: 0, vector: 0 } }, error: '' };
        }
        if (job === 'health_check') {
          return { ok: true, status: 200, answer: 'healthy', metadata: { health: { healthy: true, version: '0.4.3', components: {} } }, error: '' };
        }
        if (job === 'status') {
          return { ok: true, status: 200, answer: 'running', metadata: { status: { memory: { process_rss: '24.00 MiB' } } }, error: '' };
        }
        return { ok: false, status: 404, answer: '', metadata: {}, error: 'unknown job: ' + job };
      },
    },
  };
  return space;
}

/* ==========================================================================
 * TEST 1: Hygiene, version freeze, space-settings embed, read-only boundary
 * ========================================================================== */
test('M1: hygiene, version freeze, embed-space-settings & read-only boundary across repo/integrations', async () => {
  const pkg = JSON.parse(readFileSync(join(DSH_ROOT, 'package.json'), 'utf8'));
  assert.equal(pkg.name, '@yuening0327/dsh-steno-plugin');
  assert.equal(pkg.version, '3.5.3', 'Unified plugin version matches 3.5.3 release');
  assert.equal(rootPlugin.PLUGIN_VERSION, '3.5.3');
  assert.equal(panelVersion, '0.3.2', 'Do not bump memory panel version');

  const hasStandalonePanel = existsSync(join(STANDALONE_PANEL_ROOT, 'package.json'));
  if (hasStandalonePanel) {
    const standalonePkg = JSON.parse(readFileSync(join(STANDALONE_PANEL_ROOT, 'package.json'), 'utf8'));
    assert.equal(standalonePkg.version, '0.2.0', 'Do not bump standalone panel version');
  }

  const checkFiles = [
    join(DSH_ROOT, 'index.mjs'),
    UNIFIED_CLIENT_PATH,
    NESTED_CLIENT_PATH,
    ...(hasStandalonePanel ? [STANDALONE_CLIENT_PATH] : []),
    join(DSH_ROOT, 'plugins/dsh-memory-panel/package/lib/index.js'),
    join(DSH_ROOT, 'plugins/dsh-steno-plugin/package/index.mjs'),
    join(DSH_ROOT, 'plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs'),
    join(DSH_ROOT, 'plugins/dsh-steno-plugin/package/lib/direct-rebuild-connector.mjs'),
    join(DSH_ROOT, 'plugins/dsh-steno-plugin/package/lib/managed_backend.py'),
  ];
  const hostPathRe = /(?:^|[^A-Za-z])(?:[Ff]:[\\/]|C:[\\/]Users[\\/]1\b)/;
  for (const file of checkFiles) {
    const raw = readFileSync(file);
    assert.equal(raw.length >= 3 && raw[0] === 0xef && raw[1] === 0xbb && raw[2] === 0xbf, false, `BOM in ${file}`);
    const text = raw.toString('utf8');
    assert.equal(hostPathRe.test(text), false, `Machine-local path in ${file}`);
  }

  // Nested and standalone panel client bundles stay synchronized (in monorepo checkouts)
  if (hasStandalonePanel) {
    assert.equal(readFileSync(NESTED_CLIENT_PATH, 'utf8'), readFileSync(STANDALONE_CLIENT_PATH, 'utf8'));
  }

  // embed-space-settings check must pass with exit 0 (when running from source repo)
  const embedScript = join(DSH_ROOT, 'scripts/embed-space-settings.mjs');
  if (existsSync(embedScript)) {
    execFileSync(process.execPath, [embedScript], {
      cwd: DSH_ROOT,
      stdio: 'pipe',
    });
  }

  // Read-only panel surface unchanged (only read jobs; catalog/overview added, zero write jobs)
  assert.deepEqual([...READ_JOBS].sort(), ['health_check', 'list', 'load', 'search', 'status']);
  assert.deepEqual([...REMOTE_METHODS], ['spaces', 'list', 'load', 'search', 'diagnostics', 'hot', 'catalog', 'overview']);
  assert.equal(REBUILD_SERVICE_NAME, 'stenoRebuild');
  assert.deepEqual([...REBUILD_REMOTE_METHODS], ['capability', 'rebuild']);

  // Unified client module metadata + configForms injection
  const { React } = createMiniReact();
  const unified = loadClientBundle(UNIFIED_CLIENT_PATH, React);
  assert.equal(unified.registered.id, '@yuening0327/dsh-steno-plugin');
  assert.deepEqual([...unified.mod.inject], ['slots', 'connection', 'configForms']);
  assert.equal(typeof unified.mod.__test.ScopeBar, 'function');
  assert.equal(typeof unified.mod.__test.RebuildControl, 'function');
  assert.equal(typeof unified.mod.__test.createSpaceCache, 'function');

  // Verify registerSpaceSettings runs cleanly in apply(ctx)
  const slotRegs = [];
  unified.mod.apply({
    slots: {
      inject: (_n, cb) => cb(),
      register: (opts, comp) => { slotRegs.push({ opts, comp }); return () => {}; },
    },
    configForms: { whileServed: (_ns, cb) => cb(), get: () => ({}) },
    effect: (fn) => fn(),
    get: () => undefined,
  });
  assert.ok(slotRegs.some((s) => s.opts.name === 'sidebar.panellist' && s.opts.id === 'memory'));
  assert.ok(slotRegs.some((s) => s.opts.name === 'main' && s.opts.key === 'memory'));
  assert.ok(slotRegs.some((s) => s.opts.name === 'plugins.row.config'));
});

/* ==========================================================================
 * TEST 2: Real routing layouts + host cache + single-flight coalescing
 * ========================================================================== */
test('M2: real routing layouts (managed, legacy, external direct dataDir, external /memory) use host cache + coalescing', async () => {
  const tempDir = await mkdtemp(join(tmpdir(), 'steno-merge-m2-'));
  try {
    // 1) Managed non-legacy: <dataDir>/memory
    const managedDir = join(tempDir, 'managed-space');
    const managedMem = join(managedDir, 'memory');
    const managedHot = join(managedDir, 'hot');
    await generateNotes(managedMem, 20, 'mng');
    await createHotFixture(managedHot);

    // 2) External non-legacy with notes DIRECTLY in <dataDir> (no /memory subdir!) + reserved control/
    const extDirectDir = join(tempDir, 'external-direct');
    const extDirectHot = join(tempDir, 'external-hot');
    await generateNotes(extDirectDir, 15, 'extd');
    await mkdir(join(extDirectDir, 'control'), { recursive: true });
    await writeFile(join(extDirectDir, 'control/secret.txt'), 'NEVER_EXPOSE', 'utf8');
    await createHotFixture(extDirectHot);

    // 3) Managed legacy: <dataDir> directly with legacy:true
    const legacyDir = join(tempDir, 'legacy-space');
    await generateNotes(legacyDir, 10, 'leg');
    await mkdir(join(legacyDir, 'control'), { recursive: true });
    await writeFile(join(legacyDir, 'control/instance-token.txt'), 'NEVER_EXPOSE_LEG', 'utf8');
    await createHotFixture(join(legacyDir, 'hot'));

    const sManaged = createDiskBackedSpace({ id: 'managed-a', name: 'Managed A', dataDir: managedDir, diskRoot: managedMem, hotDir: managedHot, managed: true, legacy: false });
    const sExtDirect = createDiskBackedSpace({ id: 'ext-direct', name: 'External Direct', dataDir: extDirectDir, diskRoot: extDirectDir, hotDir: extDirectHot, managed: false, legacy: false });
    const sLegacy = createDiskBackedSpace({ id: 'default', name: 'Default Legacy', dataDir: legacyDir, diskRoot: legacyDir, hotDir: join(legacyDir, 'hot'), managed: true, legacy: true });

    const spacesMap = new Map([[sManaged.id, sManaged], [sExtDirect.id, sExtDirect], [sLegacy.id, sLegacy]]);
    const registry = {
      list: () => [...spacesMap.values()],
      panelSpaces: () => [...spacesMap.values()],
      get: (id) => spacesMap.get(id),
    };

    const logic = createPanelGateway(registry);

    // Managed non-legacy hits host cache + coalesces concurrent catalog & overview!
    const [catM, ovM] = await Promise.all([
      logic.catalog({ space: 'managed-a', includeOverview: true }),
      logic.overview({ space: 'managed-a' }),
    ]);
    assert.equal(catM.ok, true);
    assert.equal(catM.metaComplete, true);
    assert.equal(catM.items.length, 20);
    assert.equal(ovM.ok, true);
    assert.equal(ovM.overview.totalFiles, 20);
    assert.equal(sManaged._metrics.byJob.load || 0, 0, 'Zero load RPCs for managed space');
    assert.equal(logic._cacheStats().diskReads, 20, 'Single-flight coalesced to exactly 20 disk reads');
    assert.ok(logic._cacheStats().coalescedHits >= 1, 'Expected coalesced hit on concurrent sync');

    // External non-legacy direct dataDir hits host cache AND excludes control/secret.txt!
    const catExt = await logic.catalog({ space: 'ext-direct', includeOverview: true });
    assert.equal(catExt.ok, true);
    assert.equal(catExt.metaComplete, true, 'External direct dataDir must use host cache');
    assert.equal(catExt.items.length, 15);
    assert.ok(!catExt.files.some((f) => f.startsWith('control/')), 'Reserved control/ excluded for direct dataDir');
    assert.equal(sExtDirect._metrics.byJob.load || 0, 0, 'Zero load RPCs for external direct space');

    // Legacy space hits host cache AND excludes control/!
    const catLeg = await logic.catalog({ space: 'default', includeOverview: true });
    assert.equal(catLeg.ok, true);
    assert.equal(catLeg.metaComplete, true);
    assert.equal(catLeg.items.length, 10);
    assert.ok(!catLeg.files.some((f) => f.startsWith('control/')));
    assert.equal(sLegacy._metrics.byJob.load || 0, 0);

    // Unchanged hit does 0 disk reads
    const readsBefore = logic._cacheStats().diskReads;
    const catExt2 = await logic.catalog({ space: 'ext-direct', ifVersion: catExt.version });
    assert.equal(catExt2.ok, true);
    assert.equal(catExt2.unchanged, true);
    assert.equal(logic._cacheStats().diskReads, readsBefore);
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
});

/* ==========================================================================
 * TEST 3: Non-blocking cold open (list fast path before slow catalog)
 * ========================================================================== */
test('M3: cold open displays visible virtualized items immediately via fast list before slow catalog completes', async () => {
  const tempDir = await mkdtemp(join(tmpdir(), 'steno-merge-m3-'));
  try {
    const dataDir = join(tempDir, 'slow-space');
    const memDir = join(dataDir, 'memory');
    const hotDir = join(dataDir, 'hot');
    await generateNotes(memDir, 200, 'cold');
    await createHotFixture(hotDir);

    const space = createDiskBackedSpace({ id: 'slow', name: 'Slow Cold Space', dataDir, diskRoot: memDir, hotDir });
    const registry = { list: () => [space], panelSpaces: () => [space], get: (id) => (id === 'slow' ? space : null) };
    const logic = createPanelGateway(registry);

    let releaseCatalog;
    const catalogGate = new Promise((r) => { releaseCatalog = r; });
    const rpcCalls = [];

    const hostCtx = {
      get(key) {
        if (key === 'connection') {
          return {
            rpc: {
              async call(_route, method, { args }) {
                rpcCalls.push(method);
                if (method === 'stenoWorkspaces/activeSession') return { ok: true, value: { ok: true, activeSessionSpace: null } };
                if (method === 'stenoRebuild/capability') return { ok: false, error: { code: 'NOT_FOUND' } };
                const fn = method.slice('remePanel/'.length);
                if (fn === 'catalog') await catalogGate;
                const value = await logic[fn](args.input);
                return { ok: true, value };
              },
            },
          };
        }
        return undefined;
      },
    };

    const { React, mount } = createMiniReact();
    const { mod } = loadClientBundle(UNIFIED_CLIENT_PATH, React);
    mod.__test.setHost(hostCtx);
    mod.__test.clearDefaultCache();

    const store = mod.__test.createStore({ spaceCache: mod.__test.createSpaceCache() });
    const view = mount(mod.__test.MemoryPanel, { store, initialTab: 'notes', viewportHeight: 560 });

    // Wait for visible virtualized items to appear WHILE catalog is STILL BLOCKED!
    await waitFor(() => {
      const listEl = findNode(view.getTree(), (n) => n.props.className === 'dmp-list');
      return listEl && listEl.props['data-virtual-total'] === '200';
    });

    const warmingSnap = store.getSnapshot();
    assert.equal(warmingSnap.listStatus, 'ready', 'List must be ready before slow catalog finishes');
    assert.equal(warmingSnap.hostMode, 'catalog-warming');
    assert.equal(warmingSnap.indexStatus, 'catalog');
    const warmingListEl = findNode(view.getTree(), (n) => n.props.className === 'dmp-list');
    const renderedWarming = Number(warmingListEl.props['data-virtual-rendered']);
    assert.ok(renderedWarming > 0 && renderedWarming <= 25, `Visible virtualized rows expected <= 25, got ${renderedWarming}`);
    assert.equal(rpcCalls.filter((m) => m === 'remePanel/load').length, 0, 'ZERO load RPCs while catalog is warming!');

    // Clicking a visible item while catalog is still blocked loads ONLY that 1 note on demand!
    const firstBtn = findNode(warmingListEl, (n) => typeof n.props.className === 'string' && n.props.className.split(' ').includes('dmp-note'));
    assert.ok(firstBtn);
    firstBtn.props.onClick();
    await waitFor(() => Boolean(findNode(view.getTree(), (n) => n.props.className === 'dmp-detail-body')));
    assert.equal(rpcCalls.filter((m) => m === 'remePanel/load').length, 1, 'On-demand detail click triggers exactly 1 load');

    // Release slow catalog -> seamlessly upgrades to full lightweight catalog & preserves open detail!
    releaseCatalog();
    await waitFor(() => store.getSnapshot().hostMode === 'catalog' && store.getSnapshot().metaComplete === true);
    assert.equal(store.getSnapshot().indexStatus, 'ready');
    assert.equal(store.getSnapshot().overview.totalFiles, 200);
    assert.equal(rpcCalls.filter((m) => m === 'remePanel/load').length, 1, 'Catalog completion still adds 0 load RPCs');
    assert.ok(findNode(view.getTree(), (n) => n.props.className === 'dmp-detail-body'), 'Open detail preserved after catalog completes');

    view.unmount();
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
});

/* ==========================================================================
 * TEST 4: Unified client security hardening parity (space-panel.test.mjs)
 * ========================================================================== */
test('M4: unified client suppresses private URLs/paths/IDs/errors across Status, RebuildControl, Hot, Search, Timeline', async () => {
  const privateText = 'private-space http://127.0.0.1:55777 port=55777 token=secret cron=0 23 * * * retry=60 queue-body';
  const privateRe = /private-space|127\.0\.0\.1|55777|secret|cron|retry|queue-body|internal-folder/;

  const { React, mount } = createMiniReact();
  const { mod } = loadClientBundle(UNIFIED_CLIENT_PATH, React);
  const sessions = observable({ byId: { first: { id: 'first', retainedBy: { mainView: 1 } } } });
  const workspaces = observable({ items: [] });

  let failDiag = false;
  const host = {
    sessions,
    workspaces,
    connection: {
      rpc: {
        async call(_route, method) {
          if (method === 'stenoWorkspaces/activeSession') {
            return { ok: true, value: { ok: true, sessionError: { message: privateText } } };
          }
          if (method === 'stenoRebuild/capability') {
            return { ok: true, value: { ok: false, status: 403, error: { code: 'SESSION_UNAVAILABLE', message: privateText } } };
          }
          if (method === 'remePanel/spaces') {
            return {
              ok: true,
              value: {
                ok: true,
                spaces: [{ id: 'private-space', label: 'private-space', root: 'D:\\internal-folder\\control\\instance-token', endpoint: privateText }],
              },
            };
          }
          if (method === 'remePanel/list') throw new Error(privateText);
          if (method === 'remePanel/hot') return { ok: false, error: { code: 'NOT_FOUND', message: privateText } };
          if (method === 'remePanel/search') {
            return {
              ok: true,
              value: {
                ok: true,
                metadata: {
                  results: [
                    { path: '/internal-folder/settings.yaml', text: privateText, start_line: 1, end_line: 2 },
                    { path: 'digest/ok.md', text: privateText, start_line: privateText, end_line: 3 },
                    { path: 'digest/ok.md', text: '安全正文片段', start_line: 2, end_line: 3 },
                  ],
                  counts: { keyword: 1, vector: privateText },
                  empty_result: { message: privateText },
                },
              },
            };
          }
          if (failDiag) return { ok: true, value: { ok: false, status: 409, error: privateText } };
          return {
            ok: true,
            value: {
              ok: true,
              health: {
                ok: true,
                metadata: {
                  health: {
                    healthy: true,
                    version: '0.4.3',
                    components: { embedding_store: { [privateText]: { model_name: privateText, memory: privateText, dimensions: 1024 } } },
                  },
                },
              },
              status: { ok: true, metadata: { status: { memory: { process_rss: '25.70 MiB', components_total: privateText } } } },
            },
          };
        },
      },
    },
  };

  mod.__test.setHost({ get: (k) => host[k] });
  mod.__test.clearDefaultCache();
  const store = mod.__test.createStore({ spaceCache: mod.__test.createSpaceCache() });
  const view = mount(mod.__test.MemoryPanel, { initialTab: 'status', store });

  await waitFor(() => store.getSnapshot().diag.status === 'ready');

  const dumpPublic = (tree) => [textContentOf(tree), ...allLabelsOf(tree)].join('\n');
  const statusDump = dumpPublic(view.getTree());
  assert.match(statusDump, /0\.4\.3/);
  assert.match(statusDump, /25\.70 MiB/);
  assert.match(statusDump, /1024 维/);
  assert.match(store.getSnapshot().listError, /读取失败/);
  assert.match(store.getSnapshot().hot.error, /未加载/);
  assert.doesNotMatch(statusDump, privateRe, 'Status + RebuildControl leaked private text');

  // Diagnostics 409 shows safe message
  failDiag = true;
  await store.loadDiagnostics();
  const diag409Dump = dumpPublic(view.getTree());
  assert.match(diag409Dump, /配置已更改/);
  assert.doesNotMatch(diag409Dump, privateRe);

  // Search filters bad paths / malformed line numbers
  await store.runSearch('test');
  assert.equal(store.getSnapshot().search.results.length, 1);
  assert.equal(store.getSnapshot().search.results[0].text, '安全正文片段');
  assert.equal(store.getSnapshot().search.counts, null);

  // TimelineCard suppresses private error text
  const tl = mount(mod.__test.TimelineCard, {
    runtime: {
      status: 'error',
      error: privateText,
      data: { autoMemory: { recentTasks: [{ phase: 'failed', error: privateText, turns: 3, messages: 6 }] } },
    },
  });
  const tlText = dumpPublic(tl.getTree());
  assert.match(tlText, /3 轮 · 6 条消息/);
  assert.doesNotMatch(tlText, privateRe);
  tl.unmount();

  view.unmount();
  assert.equal(sessions.listeners.size + workspaces.listeners.size, 0);
});

/* ==========================================================================
 * TEST 5: Trusted session + space verification + direct_reextract E2E +
 *         explicit model confirmation + anti-queue_only + auto-refresh
 * ========================================================================== */
test('M5: trusted session + direct_reextract E2E, explicit model confirm, anti-queue_only, host+client auto-refresh & rollback', async () => {
  const tempDir = await mkdtemp(join(tmpdir(), 'steno-merge-m5-'));
  try {
    const dirA = join(tempDir, 'space-a');
    const memA = join(dirA, 'memory');
    const hotA = join(dirA, 'hot');
    const dirB = join(tempDir, 'space-b');
    const memB = join(dirB, 'memory');
    const hotB = join(dirB, 'hot');
    await generateNotes(memA, 6, 'spA');
    await generateNotes(memB, 4, 'spB');
    await createHotFixture(hotA);
    await createHotFixture(hotB);

    const directCalls = [];
    let backendModeToReturn = 'llm';
    let backendRealModelAllowed = true;
    let pollStep = 0;
    const summaryRelPath = 'digest/direct/2026-12-27/reextracted-summary.md';
    const summaryFullPath = join(memA, summaryRelPath);

    async function handleDirectReextract(job, payload, space) {
      if (job !== 'direct_reextract') return undefined;
      directCalls.push({ spaceId: space.id, payload });
      const action = payload.action;

      if (action === 'preview') {
        const isQueueOnly = backendModeToReturn === 'queue_only';
        return {
          ok: true,
          status: 200,
          answer: 'preview ok',
          metadata: {
            ok: true,
            action: 'preview',
            spaceId: space.id,
            previewId: `prv_${space.id}_${isQueueOnly ? 'qo' : 'llm'}`,
            mode: backendModeToReturn,
            realModelAllowed: backendRealModelAllowed && !isQueueOnly,
            willInvokeRealModel: backendRealModelAllowed && !isQueueOnly,
            canStart: true,
            sources: { sessionFiles: 2, authorizedTurns: 6, revokedTurns: 0 },
            protection: { protectedCount: 2, manualNotesCount: 1, unsourcedNotesCount: 1, protectedPathsSample: ['digest/manual.md'] },
            impact: { existingManagedDirectCount: 2, willRebuildManagedDirect: true, willTouchProtectedFiles: false },
          },
          error: '',
        };
      }

      if (action === 'start') {
        if (backendModeToReturn === 'queue_only') {
          return {
            ok: true,
            status: 200,
            answer: 'queued only',
            metadata: {
              ok: true,
              action: 'start',
              spaceId: space.id,
              previewId: payload.previewId,
              jobId: `job_${space.id}_qo`,
              status: 'completed',
              stage: 'completed',
              mode: 'queue_only',
              willInvokeRealModel: false,
              counts: { authorizedTurns: 6, queuedOrders: 6, committedRecords: 0, createdSummaryFiles: 0, protectedFilesPreserved: 2 },
            },
            error: '',
          };
        }
        assert.equal(payload.confirmRealModel, true, 'Backend must receive explicit confirmRealModel: true');
        pollStep = 0;
        return {
          ok: true,
          status: 200,
          answer: 'started',
          metadata: {
            ok: true,
            action: 'start',
            spaceId: space.id,
            previewId: payload.previewId,
            jobId: `job_${space.id}_001`,
            status: 'running',
            stage: 'shadow_build',
            mode: 'llm',
            willInvokeRealModel: true,
            progress: { percent: 30, processedTurns: 2, totalTurns: 6 },
            rollbackAvailable: false,
          },
          error: '',
        };
      }

      if (action === 'status') {
        if (!payload.jobId) {
          return { ok: true, status: 200, answer: 'idle', metadata: { ok: true, action: 'status', spaceId: space.id, latestJob: null }, error: '' };
        }
        pollStep += 1;
        if (pollStep === 1) {
          // Mutate disk when completing!
          await mkdir(dirname(summaryFullPath), { recursive: true });
          await writeFile(
            summaryFullPath,
            '---\nname: direct-reextracted\ndescription: 新生成的长期摘要\nmemory_tags: [direct_reextracted]\n---\n# 重新整理后的长期摘要\n',
            'utf8',
          );
          return {
            ok: true,
            status: 200,
            answer: 'completed',
            metadata: {
              ok: true,
              action: 'status',
              spaceId: space.id,
              jobId: payload.jobId,
              status: 'completed',
              stage: 'completed',
              mode: 'llm',
              willInvokeRealModel: true,
              progress: { percent: 100, processedTurns: 6, totalTurns: 6 },
              counts: { authorizedTurns: 6, queuedOrders: 0, committedRecords: 6, createdSummaryFiles: 1, protectedFilesPreserved: 2 },
              backupId: 'bak_001',
              rollbackAvailable: true,
            },
            error: '',
          };
        }
        return {
          ok: true,
          status: 200,
          answer: 'completed',
          metadata: {
            ok: true,
            action: 'status',
            spaceId: space.id,
            jobId: payload.jobId,
            status: 'completed',
            stage: 'completed',
            mode: 'llm',
            willInvokeRealModel: true,
            counts: { authorizedTurns: 6, createdSummaryFiles: 1, protectedFilesPreserved: 2 },
            rollbackAvailable: true,
          },
          error: '',
        };
      }

      if (action === 'rollback') {
        if (existsSync(summaryFullPath)) await unlink(summaryFullPath);
        return {
          ok: true,
          status: 200,
          answer: 'rolled back',
          metadata: {
            ok: true,
            action: 'rollback',
            spaceId: space.id,
            jobId: payload.jobId,
            status: 'rolled_back',
            stage: 'rolled_back',
            mode: 'llm',
            restoredFiles: 1,
            removedNewFiles: 1,
            protectedFilesVerified: 2,
          },
          error: '',
        };
      }

      return { ok: false, status: 400, answer: '', metadata: { errorCode: 'INVALID_ACTION' }, error: 'bad action' };
    }

    const spaceA = createDiskBackedSpace({ id: 'spaceA', name: '工作区 A', dataDir: dirA, diskRoot: memA, hotDir: hotA, customHandler: handleDirectReextract });
    const spaceB = createDiskBackedSpace({ id: 'spaceB', name: '工作区 B', dataDir: dirB, diskRoot: memB, hotDir: hotB, customHandler: handleDirectReextract });

    const rootSessionA = { id: 'sess-a', header: { id: 'sess-a', cwd: dirA, origin: 'user', delegationDepth: 0 } };
    const subagentSession = { id: 'sess-sub', header: { id: 'sess-sub', cwd: dirA, origin: 'subagent', delegationDepth: 1 } };
    const sessionsMap = new Map([
      [rootSessionA.id, rootSessionA],
      [subagentSession.id, subagentSession],
    ]);

    const spacesMap = new Map([[spaceA.id, spaceA], [spaceB.id, spaceB]]);
    const registry = {
      list: () => [...spacesMap.values()],
      panelSpaces: () => [...spacesMap.values()],
      get: (id) => spacesMap.get(id),
      route(session) {
        if (session === rootSessionA) return spaceA;
        throw new Error('unbound');
      },
    };

    const panelLogic = createPanelGateway(registry);
    const evictedSpaces = [];
    const rebuildLogic = createRebuildGatewayLogic({
      ctx: { sessions: sessionsMap },
      registry,
      onSpaceMutated: (ev) => {
        evictedSpaces.push(ev);
        panelLogic._evictSpace(ev.spaceId);
      },
    });

    const ownerCtx = { invocation: { peer: { principal: { kind: 'owner' } } } };
    const guestCtx = { invocation: { peer: { principal: { kind: 'guest' } } } };

    // --- A. Host security checks ---
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview' }, guestCtx)).error.code, 'FORBIDDEN');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview' }, {})).error.code, 'FORBIDDEN');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'fake-session', action: 'preview' }, ownerCtx)).error.code, 'SESSION_UNAVAILABLE');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-sub', action: 'preview' }, ownerCtx)).error.code, 'FORBIDDEN');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview', spaceId: 'spaceB' }, ownerCtx)).error.code, 'INVALID_REQUEST');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview', path: 'a.md' }, ownerCtx)).error.code, 'INVALID_REQUEST');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview', mode: 'queue_only' }, ownerCtx)).error.code, 'INVALID_REQUEST');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview', expectedSpaceId: 'spaceB' }, ownerCtx)).error.code, 'CROSS_SPACE_DENIED');
    assert.equal((await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'start', previewId: 'prv_1', confirmRealModel: false }, ownerCtx)).error.code, 'MODEL_CONFIRMATION_REQUIRED');
    assert.equal(directCalls.length, 0, 'Rejected security calls must NEVER touch backend');

    // --- B. Anti-queue_only check (never reports completed, blocks start) ---
    backendModeToReturn = 'queue_only';
    const qoPreview = await rebuildLogic.rebuild({ sessionId: 'sess-a', action: 'preview', expectedSpaceId: 'spaceA' }, ownerCtx);
    assert.equal(qoPreview.ok, true);
    assert.equal(qoPreview.data.queueOnly, true);
    assert.equal(qoPreview.data.canStart, false);
    const qoStart = await rebuildLogic.rebuild({
      sessionId: 'sess-a',
      action: 'start',
      previewId: qoPreview.data.previewId,
      confirmRealModel: true,
      expectedSpaceId: 'spaceA',
    }, ownerCtx);
    assert.equal(qoStart.ok, false);
    assert.equal(qoStart.error.code, 'REAL_MODEL_DISABLED');
    assert.equal(evictedSpaces.length, 0);

    // --- C. Full UI + Host + Backend direct_reextract E2E ---
    backendModeToReturn = 'llm';
    backendRealModelAllowed = true;
    const { React, mount } = createMiniReact();
    const { mod } = loadClientBundle(UNIFIED_CLIENT_PATH, React);
    const sessionsObs = observable({ byId: { 'sess-a': { id: 'sess-a', retainedBy: { mainView: 1 } } } });
    let caller = ownerCtx;
    const workspacesObs = observable({ items: [] });

    const rpcStub = {
      async call(_route, method, { args }) {
        if (method === 'stenoWorkspaces/activeSession') {
          return { ok: true, value: { ok: true, activeSessionSpace: { id: 'spaceA', name: '工作区 A' } } };
        }
        if (method.startsWith('stenoRebuild/')) {
          const fn = method.slice('stenoRebuild/'.length);
          const value = await rebuildLogic[fn](args.input, caller);
          return { ok: true, value };
        }
        if (method.startsWith('remePanel/')) {
          const fn = method.slice('remePanel/'.length);
          const value = await panelLogic[fn](args.input);
          return { ok: true, value };
        }
        throw new Error('Unexpected RPC: ' + method);
      },
    };
    const hostMap = { sessions: sessionsObs, workspaces: workspacesObs, connection: { rpc: rpcStub } };
    mod.__test.setHost({ get: (k) => hostMap[k] });
    mod.__test.clearDefaultCache();

    const store = mod.__test.createStore({ spaceCache: mod.__test.createSpaceCache() });
    const view = mount(mod.__test.MemoryPanel, { store, initialTab: 'status', viewportHeight: 560 });

    // Pick bound spaceA
    await waitFor(() => store.getSnapshot().spaces.status === 'ready');
    await store.setSpace('spaceA');
    await waitFor(() => store.getSnapshot().hostMode === 'catalog' && store.getSnapshot().rebuildAuth?.canRebuild === true);
    assert.equal(store.getSnapshot().paths.length, 6);
    assert.equal(store.getSnapshot().paths.includes(summaryRelPath), false);

    // Click Preview button in RebuildControl
    const previewBtn = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-primary-btn');
    assert.ok(previewBtn && !previewBtn.props.disabled, 'Preview button must be enabled for bound writable space');
    previewBtn.props.onClick();

    // Wait for preview + explicit model confirmation checkbox
    await waitFor(() => Boolean(findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-model-checkbox')));
    const startBtnBefore = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-start');
    assert.equal(startBtnBefore.props.disabled, true, 'Start button MUST remain disabled until model confirmation checkbox is checked!');

    // Check explicit confirmation checkbox -> Start button becomes enabled
    const checkbox = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-model-checkbox');
    checkbox.props.onChange({ target: { checked: true } });
    const startBtnAfter = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-start');
    assert.equal(startBtnAfter.props.disabled, false, 'Start button enabled after explicit model confirmation');

    // Start rebuild -> poll finishes -> host cache evicted + client cache invalidated + auto-refreshed!
    startBtnAfter.props.onClick();
    await waitFor(() => store.getSnapshot().paths.includes(summaryRelPath), 8000);
    assert.equal(store.getSnapshot().paths.length, 7, 'Panel auto-refreshed with newly re-extracted summary!');
    assert.ok(evictedSpaces.some((e) => e.spaceId === 'spaceA' && e.status === 'completed'), 'Host cache evicted on completion');

    // Rollback -> restores disk -> auto-refreshes panel back to 6 notes!
    const rollbackBtn = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-rollback-btn');
    assert.ok(rollbackBtn && !rollbackBtn.props.disabled, 'Rollback button must be available after completed rebuild');
    rollbackBtn.props.onClick();
    const confirmRollbackBtn = findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-rollback-confirm');
    assert.ok(confirmRollbackBtn);
    confirmRollbackBtn.props.onClick();

    await waitFor(() => !store.getSnapshot().paths.includes(summaryRelPath) && store.getSnapshot().paths.length === 6, 8000);
    assert.ok(evictedSpaces.some((e) => e.spaceId === 'spaceA' && e.status === 'rolled_back'), 'Host cache evicted on rollback');

    // A normal capability probe is scoped to A even when the target happens to be managed.
    const probe = { sessionId: 'sess-a', expectedSpaceId: 'spaceB' };
    const ordinary = await rebuildLogic.capability(probe, ownerCtx);
    assert.equal(ordinary.data.boundSpaceId, 'spaceA');
    assert.equal(ordinary.data.canRebuild, false);
    const selection = { ...probe, ownerSelection: true };
    assert.equal((await rebuildLogic.capability(selection, guestCtx)).error.code, 'FORBIDDEN');
    assert.equal((await rebuildLogic.rebuild({ ...selection, action: 'preview' }, guestCtx)).error.code, 'FORBIDDEN');
    caller = guestCtx;
    await store.setSpace('spaceB');
    await waitFor(() => store.getSnapshot().space === 'spaceB' && store.getSnapshot().hostMode === 'catalog' && store.getSnapshot().rebuildAuth?.writable === false);
    const primary = () => findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-primary-btn');
    assert.equal(primary().props.disabled, true, 'Guest cannot select a different writable space');

    // A trusted owner can explicitly select B; the session itself must stay on A.
    caller = ownerCtx;
    await store.setSpace('spaceA');
    await waitFor(() => store.getSnapshot().rebuildAuth?.boundSpaceId === 'spaceA');
    await store.setSpace('spaceB');
    await waitFor(() => store.getSnapshot().rebuildAuth?.boundSpaceId === 'spaceB');
    assert.equal(store.getSnapshot().rebuildAuth.ownerSelection, true);
    assert.equal(store.getSnapshot().rebuildAuth.canRebuild, true);
    assert.equal(primary().props.disabled, false, 'Explicit managed selection must enable preview');
    primary().props.onClick();
    await waitFor(() => Boolean(findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-model-checkbox')));
    assert.equal(registry.route(rootSessionA), spaceA);
    assert.equal(findNode(view.getTree(), (n) => n.props['data-testid'] === 'rebuild-confirm-start').props.disabled, true);

    // Idempotent mountRebuildGateway check with mock Typert protocol
    const registeredServices = [];
    const mockCtx = {
      sessions: sessionsMap,
      plugin: async (Cls) => { registeredServices.push(Cls); },
    };
    const fakeProtocol = {
      TypertRemoteService: class { constructor(c, name) { this.ctx = c; this.name = name; } },
      Remote: () => () => {},
    };
    const m1 = await mountRebuildGateway(mockCtx, registry, { protocol: fakeProtocol });
    const m2 = await mountRebuildGateway(mockCtx, registry, { protocol: fakeProtocol });
    assert.equal(m1.alreadyMounted, false);
    assert.equal(m2.alreadyMounted, true);
    assert.equal(registeredServices.length, 1, 'mountRebuildGateway must be idempotent per ctx');

    view.unmount();
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
});
