import { ensureDefaultDirs, resolveConfig, unwrapVolatile } from './lib/config.mjs';
import { Config, schema, CONFIG_JSON_SCHEMA } from './lib/schema.mjs';
import { StenoClient, normalizeQueries, buildSearchPayload, sanitizeRelativePath } from './lib/client.mjs';
import { attachHotLayer, createHotLayerController, packHotLayer, HOT_SECTION_NAME, HOT_LAYER_VERSION } from './lib/hot-layer.mjs';
import { attachQueryGuide, buildQueryGuidePrompt, buildSearchToolDescription, QUERY_GUIDE_SECTION_NAME, QUERY_GUIDE_VERSION } from './lib/query-guide.mjs';
import {
  registerStenoTools,
  legacyMode, toolDefinitions,
  TOOL_STENO_FIND,
  TOOL_STENO_HOT,
  TOOL_STENO_HOT_WRITE,
  TOOL_STENO_LIST,
  TOOL_STENO_LOAD,
  TOOL_STENO_SEARCH,
  TOOL_STENO_WRITE,
} from './lib/tools.mjs';
import { resolveDefineTool } from './lib/host.mjs';
import { SpaceRegistry } from './lib/space-registry.mjs';
import { attachMemoryLifecycle } from './lib/auto-memory.mjs';

import { mountWorkspaceGateway } from './lib/workspace-gateway.mjs';
import { mountRebuildGateway } from './lib/rebuild-gateway.mjs';

export const name = 'steno-memory';
export const PLUGIN_VERSION = '3.5.3';
export const inject = ['tools', 'sessions'];

function readCtxBaseDir(ctx) {
  try {
    if (typeof ctx?.get === 'function') {
      const fromGet = ctx.get('baseDir');
      if (typeof fromGet === 'string' && fromGet.trim()) return fromGet.trim();
    }
    if (typeof ctx?.baseDir === 'string' && ctx.baseDir.trim()) return ctx.baseDir.trim();
  } catch {
    // Cordis 4.x strict proxy throws on uninjected property access
  }
  return undefined;
}

function mountPrompt(ctx, registry, legacy) {
  const prompt = ctx.get?.('systemPrompt') ?? ctx.systemPrompt;
  if (!prompt?.section) return;
  attachQueryGuide(ctx, () => registry.config, legacy);
  // Section providers are synchronous. Fill the ordered slot in the host's
  // asynchronous assembly waterfall, only after authenticating the backend.
  prompt.section({ name: HOT_SECTION_NAME, order: registry.config.hotOrder, interpolate: false, text: '' });
  ctx.on('system-prompt/assemble', async (assembly, context, next) => {
    const slot = assembly.sections.find(section => section.name === HOT_SECTION_NAME);
    const session = context.agent?.session ?? context.session;
    if (slot && session) {
      try {
        const space = registry.route(session);
        if (space.hotEnabled && !space.hotDryRun) {
          await space.check(context.signal);
          if (registry.route(session) !== space) throw new Error('Steno binding changed');
          space.checkHot();
          slot.text = space.hot.renderForContext(ctx, { ...context, session });
          if (slot.text && space.enableWriteTools && !space.readOnly && !session.header?.delegationDepth && session.header?.origin !== 'subagent') {
            slot.text += '\n在允许记忆的主会话中，遇到用户明确要求记住的内容，或确认了会影响以后交流的偏好、纠正、经验教训、决定、项目事实时，主动提炼并调用 steno_write，不等用户提醒。先查重，修订关联旧记录，保留适用范围、日期和依据；无新增就不写。不记临时进度、猜测、凭证、禁止保存的内容或文档已有细节。'.replace('steno_write', legacy ? 'reme_write' : 'steno_write');
          }
        }
      } catch (error) {
        slot.text = '';
        ctx.logger?.error?.('Steno hot: ' + error.message);
      }
    }
    return next();
  });
}

export async function mountSpaces(ctx, options, deps) {
  const registry = new SpaceRegistry(ctx, options, { ...deps, baseDir: deps.baseDir ?? readCtxBaseDir(ctx) });
  const dispose = () => registry.dispose();
  ctx.effect?.(() => dispose, 'stenoMemory.spaces()');
  ctx.on?.('dispose', dispose);
  try {
    await registry.update();
    const defineTool = deps.defineTool ?? await resolveDefineTool();
    const legacy = legacyMode(unwrapVolatile(options), deps.env ?? process.env);
    const definitions = toolDefinitions(registry.config, legacy, true);
    const register = () => registerStenoTools(ctx, {
      registry, configSource: () => registry.config, defineTool, definitions, legacy,
    });
    if (ctx.effect) ctx.effect(register, 'stenoMemory.tools()');
    else register();
    if (ctx.inject) ctx.inject(['systemPrompt'], scope => { mountPrompt(scope, registry, legacy); });
    else if (ctx.systemPrompt) mountPrompt(ctx, registry, legacy);
    ctx.on?.('loader/volatile-update', () => {
      const pending = registry.update();
      // Cordis emits this event synchronously. Rejections are already logged;
      // callers awaiting ready still observe them.
      pending.catch(() => {});
      return pending;
    });
    ctx.on?.('session/created', session => registry.bind(session));
    for (const session of ctx.sessions?.list?.() ?? []) registry.bind(session);
    if (ctx.plugin) {
      try { await mountWorkspaceGateway(ctx, registry); }
      catch (error) { ctx.logger?.warn?.('Steno workspace settings unavailable: ' + error.message); }
      const rebuildEnv = deps?.env ?? process.env;
      const rawOpts = unwrapVolatile(options);
      const rebuildFlag = typeof rawOpts?.enableRebuild === 'boolean'
        ? rawOpts.enableRebuild
        : (rebuildEnv?.STENO_ENABLE_REBUILD == null ? true : /^(1|true|yes)$/i.test(String(rebuildEnv.STENO_ENABLE_REBUILD).trim()));
      if (rebuildFlag && deps?.enableRebuild !== false) {
        try {
          await mountRebuildGateway(ctx, registry, {
            env: rebuildEnv,
            ...(deps?.rebuild || {}),
          });
        } catch (error) {
          ctx.logger?.warn?.('Steno summary rebuild unavailable: ' + error.message);
        }
      }
    }
    attachMemoryLifecycle(ctx, registry);
    const memoryEvents = new Set(['turn/start', 'user/message', 'assistant/message', 'turn/end']);
    ctx.on?.('session/event', (session, event) => {
      if (memoryEvents.has(event?.type)) return registry.capture(session, event);
    });
    const tools = definitions.map(tool => tool.name);
    ctx.provide?.('stenoMemory', {
      version: PLUGIN_VERSION, tools, registry,
      getConfig: () => {
        const spaces = registry.list();
        const { endpoint = '', hotDir = '', tokenFile = '', authToken = '' } = spaces.length === 1 ? spaces[0] : {};
        return { ...registry.config, endpoint, hotDir, tokenFile, authToken };
      },
      get client() { return registry.list().length === 1 ? registry.list()[0].client : undefined; },
      get hot() { return registry.list().length === 1 ? registry.list()[0].hot : undefined; },
    });
    return registry;
  } catch (error) {
    await dispose();
    throw error;
  }
}

export async function apply(ctx, options = {}, deps = {}) {
  if (options.spaces !== undefined || ctx.sessions?.get) {
    await mountSpaces(ctx, options, deps);
    return;
  }
  // Legacy standalone subpath with an externally supplied client.
  const runtime = {
    baseDir: deps.baseDir ?? readCtxBaseDir(ctx),
    homeDir: deps.homeDir,
  };
  const env = deps.env ?? process.env;
  let config = resolveConfig(options, env, runtime);
  const current = () => config;

  // Out-of-the-box first-run initialization (creates empty rules.json/persona.json when needed)
  const initResult = ensureDefaultDirs(config, ctx.logger);

  const client = deps.client ?? new StenoClient(current, { fetchImpl: deps.fetchImpl ?? globalThis.fetch });
  const defineTool = deps.defineTool ?? (await resolveDefineTool());

  const legacy = legacyMode(unwrapVolatile(options), env);
  const definitions = toolDefinitions(config, legacy, false);
  const guide = attachQueryGuide(ctx, current, legacy);
  const hot = attachHotLayer(ctx, current);

  const register = () =>
    registerStenoTools(ctx, {
      client,
      configSource: () => ({ ...current(), id: 'default', legacy: true, dataDir: unwrapVolatile(options).workspaceDir }),
      definitions, legacy,
      defineTool,
    });

  if (typeof ctx.effect === 'function') {
    ctx.effect(register, 'stenoMemory.tools()');
  } else {
    register();
  }

  if (typeof ctx.on === 'function') {
    ctx.on('loader/volatile-update', () => {
      try {
        config = resolveConfig(options, env, runtime);
        ensureDefaultDirs(config, ctx.logger);
      } catch (error) {
        ctx.logger?.error?.(`steno-memory: volatile config update rejected: ${error.message}`);
      }
    });
  }

  const activeTools = definitions.map(tool => tool.name);

  if (typeof ctx.provide === 'function') {
    ctx.provide('stenoMemory', {
      version: PLUGIN_VERSION,
      tools: activeTools,
      client,
      hot: hot.controller,
      guideAttached: guide.attached,
      initializedDirs: initResult,
      getConfig: current,
    });
  }

  ctx.logger?.info?.(
    `steno-memory ${PLUGIN_VERSION} ready (endpoint=${config.endpoint}, hotAttached=${hot.attached}, guideAttached=${guide.attached}, tools=${activeTools.join(',')})`,
  );
}

export {
  SpaceRegistry,
  Config,
  schema,
  CONFIG_JSON_SCHEMA,
  resolveConfig,
  ensureDefaultDirs,
  StenoClient,
  normalizeQueries,
  buildSearchPayload,
  sanitizeRelativePath,
  attachHotLayer,
  createHotLayerController,
  packHotLayer,
  HOT_SECTION_NAME,
  HOT_LAYER_VERSION,
  attachQueryGuide,
  buildQueryGuidePrompt,
  buildSearchToolDescription,
  QUERY_GUIDE_SECTION_NAME,
  QUERY_GUIDE_VERSION,
  registerStenoTools,
  TOOL_STENO_SEARCH,
  TOOL_STENO_FIND,
  TOOL_STENO_LIST,
  TOOL_STENO_LOAD,
  TOOL_STENO_WRITE,
  TOOL_STENO_HOT,
  TOOL_STENO_HOT_WRITE,
};
