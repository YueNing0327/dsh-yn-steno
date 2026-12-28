/** Published host entry. Settings and memory RPCs are separate capabilities. */
import * as stenoPlugin from './plugins/dsh-steno-plugin/package/index.mjs';
import * as memoryPanel from './plugins/dsh-memory-panel/package/lib/index.js';
import { unwrapVolatile } from './plugins/dsh-steno-plugin/package/lib/config.mjs';
import { mountRebuildGateway } from './plugins/dsh-steno-plugin/package/lib/rebuild-gateway.mjs';

export const name = 'steno-memory';
export const PLUGIN_VERSION = '3.5.1';
export const PACKAGE_NAME = '@yuening0327/dsh-steno-plugin';
export const inject = ['tools', 'sessions'];

function enabled(option, env, fallback) {
  if (typeof option === 'boolean') return option;
  return env == null ? fallback : /^(1|true|yes)$/i.test(env.trim());
}

export async function apply(ctx, options = {}, deps = {}) {
  const env = deps.env ?? process.env;
  const raw = unwrapVolatile(options);
  const panelCacheRef = { invalidateSpace: null };
  const userOnSpaceMutated = deps?.rebuild?.onSpaceMutated;
  const onSpaceMutated = (event) => {
    try { panelCacheRef.invalidateSpace?.(event?.spaceId); } catch { /* ignore */ }
    try { userOnSpaceMutated?.(event); } catch { /* ignore */ }
  };
  const rebuildEnabled = enabled(raw.enableRebuild, env.STENO_ENABLE_REBUILD, true) && deps?.enableRebuild !== false;
  const rebuildDeps = {
    env,
    ...(deps?.rebuild || {}),
    onSpaceMutated,
  };
  const registry = await stenoPlugin.mountSpaces(ctx, options, {
    ...deps,
    enableRebuild: rebuildEnabled,
    rebuild: rebuildDeps,
  });
  if (rebuildEnabled && ctx?.plugin) {
    try {
      await mountRebuildGateway(ctx, registry, rebuildDeps);
    } catch (error) {
      ctx.logger?.warn?.('Steno summary rebuild unavailable: ' + error.message);
    }
  }
  if (enabled(raw.enableMemoryPanel, env.STENO_ENABLE_MEMORY_PANEL, true)) {
    try {
      await memoryPanel.apply(ctx, {}, {
        ...deps,
        registry,
        onPanelGatewayReady: (handle) => {
          panelCacheRef.invalidateSpace = handle?.invalidateSpace || null;
          deps?.onPanelGatewayReady?.(handle);
        },
      });
    } catch (error) {
      ctx.logger?.warn?.('Steno read-only panel unavailable: ' + error.message);
    }
  }
}

export { stenoPlugin, memoryPanel, mountRebuildGateway };
export * from './plugins/dsh-steno-plugin/package/index.mjs';
