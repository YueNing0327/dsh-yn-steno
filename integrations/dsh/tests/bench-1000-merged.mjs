/**
 * Isolated 1000-note synthetic benchmark against the ACTUAL merged
 * `repo/integrations/dsh` unified client (`client.js`) + host panel gateway
 * (`plugins/dsh-memory-panel/package/lib/index.js`) + `stenoRebuild` gateway
 * (`plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs`).
 *
 * Scenarios quantified on 1000 real markdown notes per space (~2.4 MB each):
 *   1. Cold Open (normal)          — firstVisibleMs (non-blocking list) + catalogReadyMs
 *   2. Cold Open (150ms slow disk) — proves visible items render without blocking on cold disk scan
 *   3. Warm Reopen (unmount/mount) — cache reuse + unchanged:true (0 disk reads, 0 load RPCs)
 *   4. Scroll x20 across 1000 rows — 0 RPCs, <= 25 DOM rows
 *   5. Switch Space A -> B -> A    — isolated B + instant warm A reuse (0 disk reads)
 *   6. Refresh (0 changes)         — unchanged:true (0 disk reads, tiny payload)
 *   7. Refresh (5 edit + 2 add + 3 delete) — incremental delta (only 7 disk reads)
 *   8. Detail Click (cold + cached) — 1 on-demand load RPC then 0 RPC cache hit
 *   9. Direct Rebuild Complete     — automatic host+client cache eviction & fresh catalog reload
 *
 * Run:
 *   node tests/bench-1000-merged.mjs
 */
import assert from 'node:assert/strict';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm, unlink, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { createGatewayLogic as createPanelGateway } from '../plugins/dsh-memory-panel/package/lib/index.js';
import { createRebuildGatewayLogic } from '../plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const DSH_ROOT = resolve(HERE, '..');
const UNIFIED_CLIENT_PATH = join(DSH_ROOT, 'client.js');
const NOTE_COUNT = Number(process.env.BENCH_NOTE_COUNT || 1000);
const IPC_DELAY_MS = Number(process.env.BENCH_IPC_DELAY_MS ?? 1);
const SLOW_CATALOG_MS = Number(process.env.BENCH_SLOW_CATALOG_MS ?? 150);

function fmtMs(ms) { return `${ms.toFixed(1)} ms`; }
function fmtBytes(b) {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

async function waitFor(predicate, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, 4));
  }
  throw new Error('Benchmark waitFor timeout');
}

function createMiniReact() {
  let currentComponent = null;
  function flatten(items, out = []) {
    for (const item of items) {
      if (item == null || item === false || item === true) continue;
      if (Array.isArray(item)) flatten(item, out);
      else out.push(item);
    }
    return out;
  }
  function createElement(type, props, ...children) {
    const cleanProps = props ? { ...props } : {};
    const flat = flatten(children);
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
    if (!prev || !next || prev.length !== next.length) return true;
    for (let i = 0; i < prev.length; i += 1) if (!Object.is(prev[i], next[i])) return true;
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
          if (!Object.is(val, hook.value)) { hook.value = val; comp.root.scheduleRender(); }
        },
      }));
      return [hook.value, hook.set];
    },
    useRef(initial) { return nextHook(() => ({ current: initial })); },
    useMemo(fn, deps) {
      const hook = nextHook(() => ({ deps: null, value: undefined, init: false }));
      if (!hook.init || depsChanged(hook.deps, deps)) {
        hook.value = fn(); hook.deps = deps ? deps.slice() : null; hook.init = true;
      }
      return hook.value;
    },
    useCallback(fn, deps) { return React.useMemo(() => fn, deps); },
    useEffect(fn, deps) {
      const comp = currentComponent;
      const hook = nextHook(() => ({ deps: null, cleanup: null, hasRun: false }));
      if (!hook.hasRun || depsChanged(hook.deps, deps)) comp.pendingEffects.push({ hook, fn, deps: deps ? deps.slice() : null });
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
          if (!Object.is(next, hook.snap)) { hook.snap = next; comp.root.scheduleRender(); }
        });
        comp.syncCleanups.push(() => { if (typeof hook.unsub === 'function') hook.unsub(); });
      }
      return snap;
    },
  };
  function mount(Component, initialProps = {}) {
    const instances = new Map();
    let tree = null;
    let unmounted = false;
    const root = { scheduleRender() { if (!unmounted) renderNow(); } };
    function renderNode(node, pathKey, liveKeys) {
      if (node == null || typeof node === 'boolean') return null;
      if (typeof node === 'string' || typeof node === 'number') return String(node);
      if (Array.isArray(node)) return node.map((c, i) => renderNode(c, `${pathKey}.${i}`, liveKeys)).filter((x) => x !== null);
      if (!node.$$el) return String(node);
      if (typeof node.type === 'function') {
        const keyPart = node.props && node.props.key != null ? `k:${String(node.props.key)}` : pathKey;
        const instKey = `${keyPart}@${node.type.name || 'anon'}`;
        liveKeys.add(instKey);
        let comp = instances.get(instKey);
        if (!comp) { comp = { root, hooks: [], hookIdx: 0, pendingEffects: [], syncCleanups: [] }; instances.set(instKey, comp); }
        comp.hookIdx = 0; comp.pendingEffects = [];
        const prev = currentComponent; currentComponent = comp;
        let out; try { out = node.type(node.props || {}); } finally { currentComponent = prev; }
        return renderNode(out, instKey, liveKeys);
      }
      const kids = [];
      node.children.forEach((c, i) => {
        const out = renderNode(c, `${pathKey}.${i}`, liveKeys);
        if (Array.isArray(out)) kids.push(...out);
        else if (out !== null) kids.push(out);
      });
      return { tag: node.type, props: node.props || {}, children: kids };
    }
    function flushEffects(liveKeys) {
      for (const [k, comp] of Array.from(instances.entries())) {
        if (!liveKeys.has(k)) {
          for (const h of comp.hooks) if (h && typeof h.cleanup === 'function') try { h.cleanup(); } catch { /* ignore */ }
          for (const clean of comp.syncCleanups) try { clean(); } catch { /* ignore */ }
          instances.delete(k);
        }
      }
      for (const k of liveKeys) {
        const comp = instances.get(k);
        if (!comp || !comp.pendingEffects.length) continue;
        const queue = comp.pendingEffects.slice(); comp.pendingEffects = [];
        for (const item of queue) {
          if (typeof item.hook.cleanup === 'function') try { item.hook.cleanup(); } catch { /* ignore */ }
          item.hook.deps = item.deps; item.hook.hasRun = true;
          const res = item.fn(); item.hook.cleanup = typeof res === 'function' ? res : null;
        }
      }
    }
    function renderNow() {
      const liveKeys = new Set();
      tree = renderNode(createElement(Component, initialProps), 'root', liveKeys);
      flushEffects(liveKeys);
    }
    renderNow();
    return { getTree: () => tree, unmount() { unmounted = true; flushEffects(new Set()); } };
  }
  return { React, mount };
}

function findAllNodes(node, pred, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (Array.isArray(node)) { for (const x of node) findAllNodes(x, pred, out); return out; }
  if (node.tag && pred(node)) out.push(node);
  if (Array.isArray(node.children)) for (const c of node.children) findAllNodes(c, pred, out);
  return out;
}
function findNode(node, pred) { return findAllNodes(node, pred)[0] || null; }

async function generateNotesWorkspace(memDir, count, prefix) {
  const buckets = ['digest', 'daily/2026-12-27', 'digest/direct/2026-12-27', 'topics/design', 'topics/ops'];
  for (const b of buckets) await mkdir(join(memDir, b), { recursive: true });
  const padBody = '这是一段用于合成压测的记忆正文，验证冷目录、热缓存、虚拟列表与按需详情加载性能。'.repeat(55);
  const paths = [];
  const baseTime = Date.now() - count * 1000;
  for (let i = 0; i < count; i += 1) {
    const b = buckets[i % buckets.length];
    const rel = `${b}/${prefix}-${String(i).padStart(4, '0')}.md`;
    const full = join(memDir, rel);
    const body = [
      '---',
      `name: ${prefix}-${i}`,
      `description: 主题${i}：${prefix} 合成长期记忆条目`,
      `memory_tags: [t${i % 8}, ${prefix}]`,
      '---',
      `# 笔记标题 ${prefix}-${i}`,
      '',
      `关联 [[${prefix}-${(i + 1) % count}]]`,
      '',
      padBody,
    ].join('\n');
    await writeFile(full, body, 'utf8');
    const t = new Date(baseTime + i * 1000);
    await utimes(full, t, t);
    paths.push(rel);
  }
  return paths;
}

async function listMd(rootDir, rel = '', out = []) {
  const entries = await readdir(rootDir, { withFileTypes: true });
  for (const e of entries) {
    const next = rel ? `${rel}/${e.name}` : e.name;
    if (e.isDirectory()) await listMd(join(rootDir, e.name), next, out);
    else if (/\.(md|markdown|txt|ya?ml)$/i.test(e.name)) out.push(next);
  }
  return out;
}

async function createHotFixture(hotDir) {
  await mkdir(join(hotDir, 'pools'), { recursive: true });
  await writeFile(join(hotDir, 'pools/persona.json'), JSON.stringify([{ id: 'P1', text: 'Bench' }]), 'utf8');
  await writeFile(join(hotDir, 'pools/rules.json'), JSON.stringify([{ id: 'R1', constraint: 'Fast' }]), 'utf8');
  await writeFile(join(hotDir, 'public.json'), JSON.stringify({ public: [{ id: 'PUB1', constraint: 'Cached' }] }), 'utf8');
  await writeFile(join(hotDir, 'release.json'), JSON.stringify({ count: 3 }), 'utf8');
}

function makeSpace(id, name, dataDir, hotDir, onDirect) {
  const memDir = join(dataDir, 'memory');
  return {
    id,
    name,
    endpoint: `http://127.0.0.1:${id === 'A' ? 43201 : 43202}`,
    dataDir,
    hotDir,
    managed: true,
    legacy: false,
    signature: `bench-${id}`,
    llmConfigured: true,
    backend: { llmConfigured: true },
    assertAvailable() {},
    async check() {},
    checkHot() {},
    client: {
      async request(job, payload) {
        if (IPC_DELAY_MS > 0) await new Promise((r) => setTimeout(r, IPC_DELAY_MS));
        if (job === 'direct_reextract' && onDirect) return onDirect(payload);
        if (job === 'list') return { ok: true, status: 200, answer: '', metadata: { items: await listMd(memDir) }, error: '' };
        if (job === 'load') {
          const full = join(memDir, payload.path);
          if (!existsSync(full)) return { ok: false, status: 404, answer: '', metadata: {}, error: 'not found' };
          const st = statSync(full);
          return { ok: true, status: 200, answer: await readFile(full, 'utf8'), metadata: { path: payload.path, mtime: st.mtime.toISOString(), size: st.size }, error: '' };
        }
        if (job === 'health_check') return { ok: true, status: 200, answer: 'ok', metadata: { health: { healthy: true, version: '0.4.3', components: {} } }, error: '' };
        if (job === 'status') return { ok: true, status: 200, answer: 'ok', metadata: { status: { memory: { process_rss: '22.0 MiB' } } }, error: '' };
        return { ok: false, status: 404, answer: '', metadata: {}, error: 'unknown' };
      },
    },
  };
}

async function main() {
  const temp = await mkdtemp(join(tmpdir(), 'steno-merged-bench-1000-'));
  try {
    const dirA = join(temp, 'sp-a');
    const dirB = join(temp, 'sp-b');
    const dirSlow = join(temp, 'sp-slow');
    const hotA = join(temp, 'hot-a');
    const hotB = join(temp, 'hot-b');
    const [pathsA] = await Promise.all([
      generateNotesWorkspace(join(dirA, 'memory'), NOTE_COUNT, 'benchA'),
      generateNotesWorkspace(join(dirB, 'memory'), NOTE_COUNT, 'benchB'),
      generateNotesWorkspace(join(dirSlow, 'memory'), NOTE_COUNT, 'benchSlow'),
    ]);
    await Promise.all([createHotFixture(hotA), createHotFixture(hotB)]);

    const rebuiltRel = 'digest/direct/2026-12-27/bench-rebuilt.md';
    const spaceA = makeSpace('A', 'Space A (1000)', dirA, hotA, async (payload) => {
      if (payload.action === 'preview') {
        return {
          ok: true, status: 200, answer: 'ok', error: '',
          metadata: { ok: true, action: 'preview', spaceId: 'A', previewId: 'prv_bench', mode: 'llm', realModelAllowed: true, willInvokeRealModel: true, canStart: true, sources: { authorizedTurns: 10 }, protection: { protectedCount: 2 }, impact: { existingManagedDirectCount: 5 } },
        };
      }
      if (payload.action === 'start') {
        await writeFile(join(dirA, 'memory', rebuiltRel), '---\nname: bench-rebuilt\n---\n# Rebuilt\n', 'utf8');
        return {
          ok: true, status: 200, answer: 'ok', error: '',
          metadata: { ok: true, action: 'start', spaceId: 'A', previewId: 'prv_bench', jobId: 'job_bench', status: 'completed', stage: 'completed', mode: 'llm', willInvokeRealModel: true, counts: { authorizedTurns: 10, createdSummaryFiles: 1, protectedFilesPreserved: 2 }, rollbackAvailable: true },
        };
      }
      return { ok: true, status: 200, answer: 'ok', error: '', metadata: { ok: true, action: payload.action, spaceId: 'A', latestJob: null } };
    });
    const spaceB = makeSpace('B', 'Space B (1000)', dirB, hotB);
    const spaceSlow = makeSpace('SLOW', 'Space Slow (1000)', dirSlow, hotA);

    const spacesMap = new Map([['A', spaceA], ['B', spaceB], ['SLOW', spaceSlow]]);
    const sessA = { id: 'sess-bench', header: { id: 'sess-bench', cwd: dirA, origin: 'user', delegationDepth: 0 } };
    const sessionsMap = new Map([['sess-bench', sessA]]);
    const registry = {
      list: () => [...spacesMap.values()],
      panelSpaces: () => [...spacesMap.values()],
      get: (id) => spacesMap.get(id),
      route: (s) => (s === sessA ? spaceA : null),
    };

    const panelLogic = createPanelGateway(registry);
    const rebuildLogic = createRebuildGatewayLogic({
      ctx: { sessions: sessionsMap },
      registry,
      onSpaceMutated: (ev) => panelLogic._evictSpace(ev.spaceId),
    });

    const stats = { calls: 0, byMethod: {}, responseBytes: 0 };
    const resetStats = () => { stats.calls = 0; stats.byMethod = {}; stats.responseBytes = 0; };
    const ownerCtx = { invocation: { peer: { principal: { kind: 'owner' } } } };

    let extraCatalogDelayMs = 0;
    const rpc = {
      async call(_route, method, { args }) {
        stats.calls += 1;
        const short = method.split('/')[1] || method;
        stats.byMethod[short] = (stats.byMethod[short] || 0) + 1;
        if (IPC_DELAY_MS > 0) await new Promise((r) => setTimeout(r, IPC_DELAY_MS));
        let value;
        if (method === 'stenoWorkspaces/activeSession') value = { ok: true, activeSessionSpace: { id: 'A', name: 'Space A (1000)' } };
        else if (method.startsWith('stenoRebuild/')) value = await rebuildLogic[short](args.input, ownerCtx);
        else {
          if (short === 'catalog' && extraCatalogDelayMs > 0) {
            await new Promise((r) => setTimeout(r, extraCatalogDelayMs));
          }
          value = await panelLogic[short](args.input);
        }
        stats.responseBytes += Buffer.byteLength(JSON.stringify(value), 'utf8');
        return { ok: true, value };
      },
    };

    const { React, mount } = createMiniReact();
    const storageMap = new Map();
    let registered = null;
    vm.runInNewContext(readFileSync(UNIFIED_CLIENT_PATH, 'utf8'), {
      window: { __ModuleLoader__: { load: (m) => { registered = m; } }, addEventListener() {}, removeEventListener() {} },
      localStorage: { getItem: (k) => storageMap.get(k) ?? null, setItem: (k, v) => storageMap.set(k, String(v)), removeItem: (k) => storageMap.delete(k) },
      AbortController, DOMException, setTimeout, clearTimeout, console, URL,
    });
    const mod = registered.factory((id) => (id === 'react' ? React : null));
    const sessionsObs = { list: { getSnapshot: () => ({ byId: { 'sess-bench': { id: 'sess-bench', retainedBy: { mainView: 1 } } } }), subscribe: () => () => {} } };
    const workspacesObs = { list: { getSnapshot: () => ({ items: [] }), subscribe: () => () => {} } };
    mod.__test.setHost({ get: (k) => ({ connection: { rpc }, sessions: sessionsObs, workspaces: workspacesObs }[k]) });
    mod.__test.clearDefaultCache();

    const results = {};

    // 1. Cold Open (normal)
    resetStats();
    const readsCold0 = panelLogic._cacheStats().diskReads;
    const tCold0 = performance.now();
    const view1 = mount(mod.__test.MemoryPanel, { initialTab: 'notes', viewportHeight: 560 });
    await waitFor(() => {
      const sel = findNode(view1.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select'));
      return sel && !sel.props.disabled;
    });
    findNode(view1.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select')).props.onChange({ target: { value: 'A' } });
    await waitFor(() => {
      const el = findNode(view1.getTree(), (n) => n.props.className === 'dmp-list');
      return el && el.props['data-virtual-total'] === String(NOTE_COUNT);
    });
    const firstVisibleColdMs = performance.now() - tCold0;
    await waitFor(() => panelLogic._cacheStats().fullResponses >= 1);
    const catalogColdMs = performance.now() - tCold0;
    const coldList = findNode(view1.getTree(), (n) => n.props.className === 'dmp-list');
    results.coldOpen = {
      firstVisibleMs: firstVisibleColdMs,
      ms: catalogColdMs,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsCold0,
      domRows: Number(coldList.props['data-virtual-rendered']),
    };

    // 2. Cold Open (simulated 150ms slow disk catalog) -> proves non-blocking first visible!
    extraCatalogDelayMs = SLOW_CATALOG_MS;
    resetStats();
    const fullBeforeSlow = panelLogic._cacheStats().fullResponses;
    const readsSlow0 = panelLogic._cacheStats().diskReads;
    const tSlow0 = performance.now();
    findNode(view1.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select')).props.onChange({ target: { value: 'SLOW' } });
    await waitFor(() => {
      const el = findNode(view1.getTree(), (n) => n.props.className === 'dmp-list');
      const first = el && findNode(el, (n) => typeof n.props.className === 'string' && n.props.className.split(' ').includes('dmp-note'));
      return first && String(first.props.title || '').includes('benchSlow');
    });
    const slowFirstVisibleMs = performance.now() - tSlow0;
    const slowDomRows = Number(findNode(view1.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']);
    await waitFor(() => panelLogic._cacheStats().fullResponses > fullBeforeSlow);
    const slowCatalogMs = performance.now() - tSlow0;
    extraCatalogDelayMs = 0;
    assert.ok(slowFirstVisibleMs < slowCatalogMs - 50, `Expected non-blocking firstVisible (${slowFirstVisibleMs.toFixed(1)}ms) << slow catalog (${slowCatalogMs.toFixed(1)}ms)`);
    results.coldSlow = {
      firstVisibleMs: slowFirstVisibleMs,
      ms: slowCatalogMs,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsSlow0,
      domRows: slowDomRows,
    };

    // Switch back to A before testing reopen on A
    findNode(view1.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select')).props.onChange({ target: { value: 'A' } });
    await waitFor(() => panelLogic._cacheStats().unchangedHits >= 1);

    // 3. Warm Reopen (unmount + remount on Space A)
    view1.unmount();
    resetStats();
    const readsReopen0 = panelLogic._cacheStats().diskReads;
    const unchReopen0 = panelLogic._cacheStats().unchangedHits;
    const tReopen0 = performance.now();
    const view2 = mount(mod.__test.MemoryPanel, { initialTab: 'notes', viewportHeight: 560 });
    await waitFor(() => panelLogic._cacheStats().unchangedHits > unchReopen0);
    const reopenMs = performance.now() - tReopen0;
    results.reopen = {
      ms: reopenMs,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsReopen0,
      domRows: Number(findNode(view2.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']),
    };

    // 4. Scroll x20
    resetStats();
    let maxDom = 0;
    const tScroll0 = performance.now();
    for (let i = 0; i < 20; i += 1) {
      const el = findNode(view2.getTree(), (n) => n.props.className === 'dmp-list');
      el.props.onScroll({ currentTarget: { scrollTop: i * 5000 } });
      const after = findNode(view2.getTree(), (n) => n.props.className === 'dmp-list');
      maxDom = Math.max(maxDom, Number(after.props['data-virtual-rendered']));
    }
    results.scroll20 = { ms: performance.now() - tScroll0, rpcCalls: stats.calls, loadCalls: 0, bytes: stats.responseBytes, diskReads: 0, domRows: maxDom };

    // 5a. Switch A -> B (cold B)
    resetStats();
    const readsSwB0 = panelLogic._cacheStats().diskReads;
    const fullBeforeB = panelLogic._cacheStats().fullResponses;
    const tSwB0 = performance.now();
    findNode(view2.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select')).props.onChange({ target: { value: 'B' } });
    await waitFor(() => panelLogic._cacheStats().fullResponses > fullBeforeB);
    results.switchAtoB = {
      ms: performance.now() - tSwB0,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsSwB0,
      domRows: Number(findNode(view2.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']),
    };

    // 5b. Switch B -> A (warm A)
    resetStats();
    const readsSwA0 = panelLogic._cacheStats().diskReads;
    const unchSwA0 = panelLogic._cacheStats().unchangedHits;
    const tSwA0 = performance.now();
    findNode(view2.getTree(), (n) => n.tag === 'select' && n.props.className?.includes('dmp-space-select')).props.onChange({ target: { value: 'A' } });
    await waitFor(() => panelLogic._cacheStats().unchangedHits > unchSwA0);
    results.switchBtoA = {
      ms: performance.now() - tSwA0,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsSwA0,
      domRows: Number(findNode(view2.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']),
    };

    // 6. Refresh (0 changes)
    resetStats();
    const readsRef0 = panelLogic._cacheStats().diskReads;
    const unchRef0 = panelLogic._cacheStats().unchangedHits;
    const tRef0 = performance.now();
    findAllNodes(view2.getTree(), (n) => n.tag === 'button' && n.props.className === 'dmp-btn').find((b) => b.children.join('') === '重新读取').props.onClick();
    await waitFor(() => panelLogic._cacheStats().unchangedHits > unchRef0);
    results.refreshUnchanged = {
      ms: performance.now() - tRef0,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsRef0,
      domRows: Number(findNode(view2.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']),
    };

    // 7. Refresh (5 edit + 2 add + 3 delete)
    const memA = join(dirA, 'memory');
    const future = new Date(Date.now() + 12000);
    for (let i = 0; i < 5; i += 1) {
      const full = join(memA, pathsA[i]);
      await writeFile(full, `---\nname: edited-${i}\n---\n# Edited ${i}\n`, 'utf8');
      await utimes(full, future, future);
    }
    for (let i = 0; i < 2; i += 1) {
      await writeFile(join(memA, `digest/benchA-new-${i}.md`), `---\nname: new-${i}\n---\n# New ${i}\n`, 'utf8');
    }
    for (let i = 10; i < 13; i += 1) await unlink(join(memA, pathsA[i]));

    resetStats();
    const readsDelta0 = panelLogic._cacheStats().diskReads;
    const delta0 = panelLogic._cacheStats().deltaHits;
    const tDelta0 = performance.now();
    findAllNodes(view2.getTree(), (n) => n.tag === 'button' && n.props.className === 'dmp-btn').find((b) => b.children.join('') === '重新读取').props.onClick();
    await waitFor(() => panelLogic._cacheStats().deltaHits > delta0);
    results.refreshDelta = {
      ms: performance.now() - tDelta0,
      rpcCalls: stats.calls,
      loadCalls: stats.byMethod.load || 0,
      bytes: stats.responseBytes,
      diskReads: panelLogic._cacheStats().diskReads - readsDelta0,
      domRows: Number(findNode(view2.getTree(), (n) => n.props.className === 'dmp-list').props['data-virtual-rendered']),
    };

    // 8. Detail click (cold + cached)
    resetStats();
    const visibleNotes = findAllNodes(
      findNode(view2.getTree(), (n) => n.props.className === 'dmp-list'),
      (n) => typeof n.props.className === 'string' && n.props.className.split(' ').includes('dmp-note'),
    );
    const n1 = visibleNotes[6] || visibleNotes[0];
    const n2 = visibleNotes[7] || visibleNotes[1];
    const tDet0 = performance.now();
    n1.props.onClick();
    await waitFor(() => Boolean(findNode(view2.getTree(), (n) => n.props.className === 'dmp-detail-body')));
    results.detailCold = { ms: performance.now() - tDet0, rpcCalls: stats.calls, loadCalls: stats.byMethod.load || 0, bytes: stats.responseBytes, diskReads: 0, domRows: visibleNotes.length };
    n2.props.onClick();
    await waitFor(() => (stats.byMethod.load || 0) >= 2);
    resetStats();
    const tDetHit0 = performance.now();
    n1.props.onClick();
    results.detailCached = { ms: performance.now() - tDetHit0, rpcCalls: stats.calls, loadCalls: stats.byMethod.load || 0, bytes: stats.responseBytes, diskReads: 0, domRows: visibleNotes.length };

    // 9. Direct rebuild completion triggers automatic host cache eviction + fresh reload
    const evictBefore = panelLogic._cacheStats().evictions;
    const pv = await rebuildLogic.rebuild({ sessionId: 'sess-bench', action: 'preview', expectedSpaceId: 'A' }, ownerCtx);
    assert.equal(pv.ok, true);
    const st = await rebuildLogic.rebuild({ sessionId: 'sess-bench', action: 'start', previewId: pv.data.previewId, confirmRealModel: true, expectedSpaceId: 'A' }, ownerCtx);
    assert.equal(st.ok, true);
    assert.equal(st.data.status, 'completed');
    assert.ok(panelLogic._cacheStats().evictions > evictBefore, 'Host cache evicted automatically on rebuild complete');
    const afterRebuild = await panelLogic.catalog({ space: 'A' });
    assert.ok(afterRebuild.files.includes(rebuiltRel), 'Fresh catalog immediately includes rebuilt note');

    // Assertions on key performance invariants
    assert.equal(results.coldOpen.loadCalls, 0);
    assert.equal(results.coldSlow.loadCalls, 0);
    assert.equal(results.reopen.diskReads, 0);
    assert.equal(results.reopen.loadCalls, 0);
    assert.equal(results.scroll20.rpcCalls, 0);
    assert.ok(results.scroll20.domRows <= 25);
    assert.equal(results.switchBtoA.diskReads, 0);
    assert.equal(results.refreshUnchanged.diskReads, 0);
    assert.equal(results.refreshDelta.diskReads, 7);
    assert.equal(results.detailCold.loadCalls, 1);
    assert.equal(results.detailCached.loadCalls, 0);

    console.log(`\n=== Merged Unified Client + Host 1000-Note Benchmark (N=${NOTE_COUNT}, IPC=${IPC_DELAY_MS}ms, slowDisk=${SLOW_CATALOG_MS}ms) ===`);
    console.log('Scenario'.padEnd(28) + 'FirstVis'.padStart(11) + 'Total'.padStart(11) + 'RPC'.padStart(6) + 'Load'.padStart(6) + 'Bytes'.padStart(11) + 'DiskRd'.padStart(8) + 'DOM'.padStart(6));
    console.log('-'.repeat(87));
    const table = [
      ['1. Cold Open (normal)', 'coldOpen'],
      ['2. Cold Open (slow disk)', 'coldSlow'],
      ['3. Warm Reopen', 'reopen'],
      ['4. Scroll x20 (1000 rows)', 'scroll20'],
      ['5a. Switch A->B (cold B)', 'switchAtoB'],
      ['5b. Switch B->A (warm A)', 'switchBtoA'],
      ['6. Refresh (0 changes)', 'refreshUnchanged'],
      ['7. Refresh (5m+2a+3d)', 'refreshDelta'],
      ['8a. Detail Click (cold)', 'detailCold'],
      ['8b. Detail Click (cached)', 'detailCached'],
    ];
    for (const [label, key] of table) {
      const r = results[key];
      console.log(
        label.padEnd(28) +
        (r.firstVisibleMs != null ? fmtMs(r.firstVisibleMs) : '—').padStart(11) +
        fmtMs(r.ms).padStart(11) +
        String(r.rpcCalls).padStart(6) +
        String(r.loadCalls).padStart(6) +
        fmtBytes(r.bytes).padStart(11) +
        String(r.diskReads).padStart(8) +
        String(r.domRows).padStart(6),
      );
    }
    console.log('[PASS] Rebuild direct_reextract completion evicted host cache and refreshed catalog with newly generated note.');
    view2.unmount();
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}

await main();
