/**
 * Host gateway facade for `stenoRebuild` (independent of read-only `remePanel`).
 * Connects trusted owner root sessions to `POST /direct_reextract` on the bound
 * writable space with explicit real-model confirmation and anti-`queue_only` guards.
 */
import {
  CONNECTOR_VERSION,
  REBUILD_SERVICE_NAME,
  REBUILD_REMOTE_METHODS,
  isLoopbackEndpoint,
  scrubHostText,
  safeSpaceLabel,
  rebuildFailure,
  createDirectBackendAdapter,
  createConnectedRebuildGateway,
  mountConnectedRebuildGateway,
} from './direct-rebuild-connector.mjs';

export const DEFAULT_CONNECTOR_OPTIONS = Object.freeze({
  backendMode: 'llm',
  endpointMode: 'auto',
  allowLegacyFallback: false,
  directJobName: 'direct_reextract',
});

export function createRebuildGatewayLogic(options = {}) {
  return createConnectedRebuildGateway({
    ...options,
    adapterOptions: {
      ...DEFAULT_CONNECTOR_OPTIONS,
      ...(options.adapterOptions || {}),
    },
  });
}

export async function mountRebuildGateway(ctx, registry, options = {}) {
  return mountConnectedRebuildGateway(ctx, registry, {
    ...options,
    adapterOptions: {
      ...DEFAULT_CONNECTOR_OPTIONS,
      ...(options.adapterOptions || {}),
    },
  });
}

export {
  CONNECTOR_VERSION,
  REBUILD_SERVICE_NAME,
  REBUILD_REMOTE_METHODS,
  isLoopbackEndpoint,
  scrubHostText,
  safeSpaceLabel,
  rebuildFailure,
  createDirectBackendAdapter,
  createConnectedRebuildGateway,
  mountConnectedRebuildGateway,
};
