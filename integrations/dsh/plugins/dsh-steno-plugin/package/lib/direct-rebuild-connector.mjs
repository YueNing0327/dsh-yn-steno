/**
 * Connector bridge between `rebuild-ui/host/rebuild-gateway.snippet.mjs` and the
 * real `backend/API.md` (`POST /direct_reextract`) + `steno-unified-3.3.0` host.
 *
 * Key responsibilities:
 *   1. Patch endpoint & schema mismatches between `rebuild-ui` (4 split jobs,
 *      snake_case, top-level status) and real `backend/` (`POST /direct_reextract`,
 *      camelCase, `sources/protection/impact`, `latestJob` on jobless `status`,
 *      `errorCode` camelCase).
 *   2. Enforce explicit real-model confirmation (`confirmRealModel === true` on `start`)
 *      and NEVER report `queue_only` completions as finished summary rebuilds.
 *   3. Preserve all `stenoRebuild` zero-trust host security invariants (owner principal,
 *      live registered root session, non-subagent, no space/path/mode overrides,
 *      cross-space previewId/jobId isolation, loopback check, TOCTOU double-check,
 *      scrubbed outputs).
 *   4. Trigger host-side cache invalidation (`onSpaceMutated`) when a real rebuild or
 *      rollback mutates space files.
 *   5. Support dynamic endpoint probing & configurable parameters while `model-adapter/`
 *      and `integration/` evolve independently.
 */
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const CONNECTOR_VERSION = '1.0.0-direct';
export const REBUILD_SERVICE_NAME = 'stenoRebuild';
export const REBUILD_REMOTE_METHODS = Object.freeze(['capability', 'rebuild']);

const ALLOWED_ACTIONS = new Set(['preview', 'start', 'status', 'rollback']);
const ALLOWED_REBUILD_KEYS = new Set([
  'sessionId',
  'action',
  'previewId',
  'jobId',
  'expectedSpaceId',
  'ownerSelection',
  'confirmRealModel',
  'idempotencyKey',
]);
const ALLOWED_CAPABILITY_KEYS = new Set(['sessionId', 'expectedSpaceId', 'ownerSelection']);

const SAFE_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const SAFE_SPACE_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const MAX_TRACKED_BINDINGS = 512;
const MOUNTED_CONTEXTS = new WeakSet();

const STAGE_LABELS = Object.freeze({
  queued: '排队等待后台执行',
  preparing: '准备授权原文与保护清单',
  shadow_build: '影子工作区重新提取摘要',
  shadow_validate: '影子校验与受保护笔记核验',
  backup: '创建回滚备份快照',
  swap: '受保护原子切换',
  reindex: '刷新记忆索引',
  completed: '摘要重整已完成',
  failed: '摘要重整失败（旧库完好）',
  rolled_back: '已回滚至整理前快照',
  rolling_back: '正在恢复备份快照',
  queued_only: '仅已入队（未调用模型，尚未完成摘要重整）',
  awaiting_model: '等待模型就绪（仅已入队，尚未完成摘要重整）',
  pending_model: '等待模型就绪（仅已入队，尚未完成摘要重整）',
});

export function isLoopbackEndpoint(endpoint) {
  const match = typeof endpoint === 'string' && /^http:\/\/127\.0\.0\.1:([1-9]\d{0,4})$/.exec(endpoint);
  if (!match) return false;
  const port = Number(match[1]);
  return Number.isInteger(port) && port >= 1 && port <= 65535;
}

export function scrubHostText(value) {
  return String(value == null ? '' : value)
    .replace(/\n\s*at\s[\s\S]*$/, '')
    .replace(/\b(?:Bearer|X-ReMe-API-Token)\s*[:=]?\s*[A-Za-z0-9._-]{8,}/gi, '[redacted]')
    .replace(/\b(?:sk|rk|pk|tok|key)-[A-Za-z0-9._-]{8,}\b/g, '[redacted]')
    .replace(/\b(?:https?|wss?):\/\/(?:127(?:\.\d{1,3}){3}|localhost|0\.0\.0\.0|\[::1\])(?::\d+)?[^\s"'，。；;）)]*/gi, '本机服务')
    .replace(/\b(?:127(?:\.\d{1,3}){3}|localhost|0\.0\.0\.0)(?::\d+)?/gi, '本机服务')
    .replace(/(^|[\s"'(（:：=])[A-Za-z]:[\\/][^\s"'，。；;）)]*/g, '$1…')
    .replace(/(^|[\s"'(（:：=])\\\\[^\s"'，。；;）)]+/g, '$1…')
    .replace(/(^|[\s"'(（:：=])\/(?:Users|home|root|tmp|var|opt|private|mnt|srv|etc)\/[^\s"'，。；;）)]*/g, '$1…')
    .trim()
    .slice(0, 300);
}

export function safeSpaceLabel(space) {
  if (!space) return '';
  if (space.id === 'default') return '默认记忆库';
  const raw = typeof space.name === 'string' ? space.name.trim() : '';
  const cleaned = scrubHostText(raw);
  return cleaned && cleaned !== space.id ? cleaned : space.id;
}

export function rebuildFailure(code, message, status = 400, field, extra = undefined) {
  const error = { code, message: scrubHostText(message) || '摘要重整请求被拒绝。' };
  if (field) error.field = field;
  const out = { ok: false, status, error };
  if (extra && typeof extra === 'object') {
    if (typeof extra.activeJobId === 'string' && SAFE_ID_PATTERN.test(extra.activeJobId)) {
      out.activeJobId = extra.activeJobId;
    }
  }
  return out;
}

function isPlainObject(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  if (proto === null || proto === Object.prototype) return true;
  return Object.getPrototypeOf(proto) === null && Object.prototype.toString.call(value) === '[object Object]';
}

function validateSessionId(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 256 || /[\p{Cc}\\/]/u.test(trimmed) || trimmed.includes('..')) {
    return null;
  }
  return trimmed;
}

function validateOpaqueId(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!SAFE_ID_PATTERN.test(trimmed) || trimmed.includes('..')) return null;
  return trimmed;
}

function assertAllowlistedKeys(input, allowedSet) {
  if (!isPlainObject(input)) {
    return rebuildFailure('INVALID_REQUEST', '请求参数必须为对象。', 400, 'input');
  }
  for (const key of Object.keys(input)) {
    if (!allowedSet.has(key) || key === '__proto__' || key === 'constructor' || key === 'prototype') {
      return rebuildFailure('INVALID_REQUEST', '包含未授权或禁止的参数字段。', 400, key);
    }
  }
  return null;
}

function sanitizeSamplePaths(raw) {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((item) => typeof item === 'string' && item.trim() && !/^[A-Za-z]:[\\/]|^\/|^\\|\.\.|[\p{Cc}]/u.test(item))
    .slice(0, 6);
}

function rememberBounded(map, key, value) {
  if (!key) return;
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > MAX_TRACKED_BINDINGS) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
}

function rememberBoundedSet(set, key) {
  if (!key) return;
  if (set.has(key)) set.delete(key);
  set.add(key);
  while (set.size > MAX_TRACKED_BINDINGS) {
    const oldest = set.values().next().value;
    set.delete(oldest);
  }
}

function isQueueOnlyExecution(body, configuredMode, allowSyntheticMode) {
  const mode = String(body?.mode || '').toLowerCase();
  if (mode === 'queue_only') return true;
  if (allowSyntheticMode && (mode === 'synthetic' || mode === 'extractor')) return false;
  if (mode === 'llm') {
    if (body?.willInvokeRealModel === false) return true;
    return false;
  }
  // If backend omitted mode but returned queue-only style counts with zero committed/created files
  const counts = body?.counts && typeof body.counts === 'object' ? body.counts : null;
  if (
    counts &&
    Number(counts.queuedOrders || 0) > 0 &&
    Number(counts.committedRecords || 0) === 0 &&
    Number(counts.createdSummaryFiles || 0) === 0 &&
    body?.willInvokeRealModel === false
  ) {
    return true;
  }
  return configuredMode === 'queue_only';
}

function normalizeJobObject(action, body, space, { configuredMode, allowSyntheticMode }) {
  const label = safeSpaceLabel(space);
  const progress = body?.progress && typeof body.progress === 'object' ? body.progress : body || {};
  const counts = body?.counts && typeof body.counts === 'object' ? body.counts : {};
  const rawStatus = String(body?.status ?? (action === 'rollback' ? 'rolled_back' : 'idle'));
  const rawStage = String(body?.stage ?? body?.phase ?? rawStatus);
  const queueOnly = isQueueOnlyExecution(body, configuredMode, allowSyntheticMode);

  // CRITICAL: NEVER report queue_only as a completed summary rebuild!
  let status = rawStatus;
  let phase = rawStage;
  let errorCode = String(body?.errorCode ?? body?.error_code ?? '').trim();
  let error = scrubHostText(body?.error ?? '');
  let completedRebuild = rawStatus === 'completed' && !queueOnly;

  if (queueOnly && (rawStatus === 'completed' || rawStatus === 'queued' || rawStatus === 'running')) {
    if (rawStatus === 'completed') {
      status = 'queued_only';
      phase = 'queued_only';
      completedRebuild = false;
      errorCode = errorCode || 'QUEUE_ONLY_NOT_COMPLETED';
      error =
        error ||
        '当前后端处于仅入队模式（queue_only），仅生成了待处理队列订单，未调用摘要模型，摘要尚未重新生成。';
    }
  }

  const total = Math.max(
    0,
    Number(progress.totalTurns ?? progress.total ?? counts.authorizedTurns ?? 0) || 0,
  );
  const processed = Math.max(
    0,
    Number(progress.processedTurns ?? progress.processed ?? 0) || 0,
  );
  const percentRaw = Number(progress.percent);
  const percent = Number.isFinite(percentRaw)
    ? Math.max(0, Math.min(100, Math.round(percentRaw)))
    : total > 0
      ? Math.min(100, Math.round((processed / total) * 100))
      : status === 'completed' || status === 'rolled_back'
        ? 100
        : 0;

  const succeeded = Math.max(
    0,
    Number(
      counts.createdSummaryFiles ??
        counts.committedRecords ??
        progress.succeeded ??
        0,
    ) || 0,
  );
  const failed = Math.max(0, Number(progress.failed ?? 0) || 0);
  const protectedSkipped = Math.max(
    0,
    Number(
      counts.protectedFilesPreserved ??
        body?.protectedFilesVerified ??
        progress.protectedSkipped ??
        progress.protected_skipped ??
        0,
    ) || 0,
  );
  const queuedOrders = Math.max(0, Number(counts.queuedOrders ?? 0) || 0);
  const restoredCount = Math.max(
    0,
    Number(body?.restoredFiles ?? body?.restoredCount ?? body?.restored_count ?? 0) || 0,
  );
  const removedNewFiles = Math.max(0, Number(body?.removedNewFiles ?? 0) || 0);

  const stageLabel =
    scrubHostText(progress.stageLabel ?? progress.stage_label ?? '') ||
    STAGE_LABELS[phase] ||
    STAGE_LABELS[status] ||
    '';

  const canRollback =
    action === 'rollback'
      ? false
      : Boolean(body?.rollbackAvailable ?? body?.canRollback ?? body?.can_rollback);

  return {
    action,
    jobId: String(body?.jobId ?? body?.job_id ?? '').trim(),
    previewId: String(body?.previewId ?? body?.preview_id ?? '').trim(),
    spaceId: space.id,
    spaceLabel: label,
    status,
    phase,
    executionMode: String(body?.mode || configuredMode || ''),
    queueOnly,
    willInvokeRealModel: Boolean(body?.willInvokeRealModel),
    completedRebuild,
    deduplicated: Boolean(body?.deduplicated),
    progress: {
      processed,
      total,
      percent,
      succeeded,
      failed,
      protectedSkipped,
      queuedOrders,
      stageLabel,
    },
    counts: {
      authorizedTurns: Math.max(0, Number(counts.authorizedTurns ?? total) || 0),
      queuedOrders,
      committedRecords: Math.max(0, Number(counts.committedRecords ?? 0) || 0),
      createdSummaryFiles: Math.max(0, Number(counts.createdSummaryFiles ?? 0) || 0),
      protectedFilesPreserved: protectedSkipped,
      revokedTurnsSkipped: Math.max(0, Number(counts.revokedTurnsSkipped ?? 0) || 0),
      dailyIndexesUpdated: Math.max(0, Number(counts.dailyIndexesUpdated ?? 0) || 0),
    },
    restoredCount,
    removedNewFiles,
    protectedUntouched: (body?.protectedUntouched ?? body?.protected_untouched) !== false,
    rawUntouched: (body?.rawUntouched ?? body?.raw_untouched) !== false,
    canRollback,
    rollbackId: body?.backupId ?? body?.rollbackId ?? body?.rollback_id ?? null,
    errorCode,
    error,
    startedAt: typeof (body?.startedAt ?? body?.started_at) === 'string' ? (body.startedAt ?? body.started_at) : '',
    updatedAt: typeof (body?.updatedAt ?? body?.updated_at) === 'string' ? (body.updatedAt ?? body.updated_at) : '',
    finishedAt:
      typeof (body?.finishedAt ?? body?.finished_at ?? body?.rolledBackAt) === 'string'
        ? (body.finishedAt ?? body.finished_at ?? body.rolledBackAt)
        : '',
  };
}

/**
 * Adapter speaking the real `backend/API.md` (`POST /direct_reextract`) protocol,
 * while remaining configurable for endpoint mode, execution mode, and legacy fallback.
 */
export function createDirectBackendAdapter(options = {}) {
  const endpointMode = options.endpointMode || 'auto'; // 'direct' | 'auto' | 'legacy'
  const directJobName = options.directJobName || 'direct_reextract';
  const legacyJobs = Object.freeze({
    preview: 'rebuild_summaries_preview',
    start: 'rebuild_summaries_start',
    status: 'rebuild_summaries_status',
    rollback: 'rebuild_summaries_rollback',
    ...(options.legacyJobs || {}),
  });
  const allowLegacyFallback = Boolean(options.allowLegacyFallback);
  const backendMode = options.backendMode || 'llm'; // NEVER silently default to queue_only
  const allowSyntheticMode = Boolean(
    options.allowSyntheticMode ?? (backendMode === 'synthetic' || backendMode === 'extractor'),
  );
  const updateDailyIndex = options.updateDailyIndex !== false;
  const waitOnStart = Boolean(options.waitOnStart);

  return {
    endpointMode,
    directJobName,
    legacyJobs,
    allowLegacyFallback,
    backendMode,
    allowSyntheticMode,

    jobFor(action, protocolKind = 'direct') {
      return protocolKind === 'legacy' ? legacyJobs[action] : directJobName;
    },

    buildPayload(action, validated, space, protocolKind = 'direct') {
      if (protocolKind === 'legacy') {
        if (action === 'preview') return {};
        if (action === 'start') {
          return {
            preview_id: validated.previewId,
            confirm_real_model: validated.confirmRealModel === true,
            ...(validated.idempotencyKey ? { idempotency_key: validated.idempotencyKey } : {}),
          };
        }
        if (action === 'rollback') return { job_id: validated.jobId };
        if (action === 'status') return validated.jobId ? { job_id: validated.jobId } : {};
        throw new Error('Unsupported rebuild action');
      }

      // Real backend/API.md (`POST /direct_reextract`) camelCase payload
      if (action === 'preview') {
        return {
          action: 'preview',
          spaceId: space.id,
          mode: backendMode,
          updateDailyIndex,
        };
      }
      if (action === 'start') {
        const payload = {
          action: 'start',
          spaceId: space.id,
          previewId: validated.previewId,
          confirmRealModel: validated.confirmRealModel === true,
          wait: waitOnStart,
        };
        if (validated.idempotencyKey) payload.idempotencyKey = validated.idempotencyKey;
        return payload;
      }
      if (action === 'status') {
        const payload = { action: 'status', spaceId: space.id };
        if (validated.jobId) payload.jobId = validated.jobId;
        return payload;
      }
      if (action === 'rollback') {
        return {
          action: 'rollback',
          spaceId: space.id,
          jobId: validated.jobId,
        };
      }
      throw new Error('Unsupported rebuild action');
    },

    normalizeResponse(action, response, space, protocolKind = 'direct') {
      const meta = response && typeof response.metadata === 'object' && response.metadata ? response.metadata : {};
      const body =
        protocolKind === 'legacy' && meta.rebuild && typeof meta.rebuild === 'object' ? meta.rebuild : meta;
      const label = safeSpaceLabel(space);

      if (action === 'preview') {
        const hasDirectShape = Boolean(body.sources || body.protection || body.impact);
        const sources = body.sources && typeof body.sources === 'object' ? body.sources : {};
        const protection = body.protection && typeof body.protection === 'object' ? body.protection : {};
        const impact = body.impact && typeof body.impact === 'object' ? body.impact : {};
        const summary = body.summary && typeof body.summary === 'object' ? body.summary : body;
        const estimate = body.estimate && typeof body.estimate === 'object' ? body.estimate : body;

        const protectedHandwrittenCount =
          Number(
            protection.manualNotesCount ??
              summary.protectedHandwrittenCount ??
              summary.protected_handwritten_count ??
              0,
          ) || 0;
        const protectedSourcelessCount =
          Number(
            protection.unsourcedNotesCount ??
              summary.protectedSourcelessCount ??
              summary.protected_sourceless_count ??
              0,
          ) || 0;
        const legacySessionSummariesPreserved =
          Number(protection.legacySessionSummariesPreserved ?? 0) || 0;
        const protectedCount =
          Number(
            protection.protectedCount ??
              summary.protectedCount ??
              summary.protected_count ??
              protectedHandwrittenCount + protectedSourcelessCount,
          ) || 0;

        const authorizedTurns = Number(sources.authorizedTurns ?? 0) || 0;
        const existingManagedDirectCount = Number(impact.existingManagedDirectCount ?? 0) || 0;
        const rebuildCount = hasDirectShape
          ? authorizedTurns
          : Number(summary.rebuildCount ?? summary.rebuild_count ?? 0) || 0;
        const unchangedCount = hasDirectShape
          ? Math.max(0, Number(sources.revokedTurns ?? 0) || 0)
          : Number(summary.unchangedCount ?? summary.unchanged_count ?? 0) || 0;
        const totalNotes = hasDirectShape
          ? Math.max(existingManagedDirectCount + protectedCount, rebuildCount + protectedCount)
          : Number(summary.totalNotes ?? summary.total_notes ?? rebuildCount + protectedCount + unchangedCount) || 0;

        const previewId = String(body.previewId ?? body.preview_id ?? '').trim();
        const executionMode = String(body.mode || (hasDirectShape ? backendMode : 'llm'));
        const rawModelErrorCode = String(body.modelErrorCode ?? body.model_error_code ?? '').trim().toUpperCase();
        const modelErrorCode = /^[A-Z][A-Z0-9_]{2,63}$/.test(rawModelErrorCode) ? rawModelErrorCode : '';
        const realModelAllowed =
          body.realModelAllowed !== undefined ? Boolean(body.realModelAllowed) : protocolKind === 'legacy';
        const willInvokeRealModel =
          body.willInvokeRealModel !== undefined
            ? Boolean(body.willInvokeRealModel)
            : executionMode === 'llm' && realModelAllowed;

        const queueOnly =
          executionMode === 'queue_only' ||
          (!allowSyntheticMode && executionMode === 'llm' && (!realModelAllowed || !willInvokeRealModel));

        const blockingReasons = Array.isArray(body.blockingReasons)
          ? body.blockingReasons.map(scrubHostText).filter(Boolean).slice(0, 6)
          : [];
        const safeWarnings = Array.isArray(body.warnings)
          ? body.warnings.map(scrubHostText).filter(Boolean).slice(0, 5)
          : [];

        if (queueOnly) {
          const msg =
            executionMode === 'queue_only'
              ? '当前后端处于仅入队模式（queue_only），不会调用摘要模型生成长期摘要，不可作为完成重整提交。'
              : modelErrorCode === 'REMOTE_MODEL_DISABLED'
                ? '当前空间的远端模型重提未获服务端授权（REMOTE_MODEL_DISABLED），暂不可启动远端模型重整。'
                : '当前后端未开启真模型重提（REAL_MODEL_DISABLED），尚未接入可用摘要模型执行器，暂不可启动真模型重整。';
          if (
            !blockingReasons.some(
              (item) =>
                item.includes('queue_only') ||
                item.includes('REAL_MODEL_DISABLED') ||
                item.includes('REMOTE_MODEL_DISABLED'),
            )
          ) {
            blockingReasons.push(msg);
          }
          if (!safeWarnings.includes(msg)) safeWarnings.unshift(msg);
        }

        const safeSamples = sanitizeSamplePaths(
          protection.protectedPathsSample ?? body.protectedSamples ?? body.protected_samples,
        );

        const modelHintRaw = scrubHostText(estimate.modelHint ?? estimate.model_hint ?? '');
        const modelHint =
          modelHintRaw ||
          (queueOnly
            ? '未启用真模型（仅入队 / REAL_MODEL_DISABLED）'
            : willInvokeRealModel
              ? space.backend?.hostModel
                ? '宿主模型（需显式确认调用）'
                : '已启用真实摘要模型（需显式确认调用）'
              : allowSyntheticMode
                ? `受控合成/测试模式（${executionMode}，需显式确认）`
                : '未确认模型执行器');

        const backendCanStart = (body.canStart ?? body.can_start) !== false;
        const canStart = Boolean(
          backendCanStart &&
            rebuildCount > 0 &&
            previewId &&
            !queueOnly &&
            (willInvokeRealModel || (allowSyntheticMode && (executionMode === 'synthetic' || executionMode === 'extractor'))),
        );

        return {
          action: 'preview',
          previewId,
          spaceId: space.id,
          spaceLabel: label,
          expiresAt: typeof (body.expiresAt ?? body.expires_at) === 'string' ? (body.expiresAt ?? body.expires_at) : '',
          executionMode,
          queueOnly,
          realModelAllowed,
          willInvokeRealModel,
          modelErrorCode,
          requiresModelConfirmation: true,
          blockingReasons,
          summary: {
            totalNotes,
            rebuildCount,
            protectedCount,
            protectedHandwrittenCount,
            protectedSourcelessCount,
            legacySessionSummariesPreserved,
            existingManagedDirectCount,
            unchangedCount,
            sessionFiles: Number(sources.sessionFiles ?? 0) || 0,
            authorizedTurns,
            revokedTurns: Number(sources.revokedTurns ?? 0) || 0,
            rawUntouched: (summary.rawUntouched ?? summary.raw_untouched) !== false,
          },
          estimate: {
            llmCalls: queueOnly ? 0 : Number(estimate.llmCalls ?? estimate.llm_calls ?? rebuildCount) || 0,
            estimatedTokens: Number(estimate.estimatedTokens ?? estimate.estimated_tokens ?? 0) || 0,
            estimatedDurationSec: Number(estimate.estimatedDurationSec ?? estimate.estimated_duration_sec ?? 0) || 0,
            modelHint,
          },
          protectedSamples: safeSamples,
          warnings: safeWarnings,
          canStart,
        };
      }

      if (action === 'status' && !body.jobId && !body.job_id) {
        // Real backend returns `{ activeJobId, latestJob, recentJobs, rollbackableBackups, queueStats }`
        // when `jobId` is omitted! Unwrap `latestJob` so refresh-resume works seamlessly.
        const latest = body.latestJob && typeof body.latestJob === 'object' ? body.latestJob : null;
        if (latest) {
          return normalizeJobObject('status', latest, space, {
            configuredMode: backendMode,
            allowSyntheticMode,
          });
        }
        return normalizeJobObject(
          'status',
          { status: 'idle', jobId: '', mode: backendMode },
          space,
          { configuredMode: backendMode, allowSyntheticMode },
        );
      }

      return normalizeJobObject(action, body, space, {
        configuredMode: backendMode,
        allowSyntheticMode,
      });
    },

    mapBackendError(response) {
      const status = Number(response?.status || 0);
      const meta = response?.metadata && typeof response.metadata === 'object' ? response.metadata : {};
      const code = String(meta.errorCode ?? meta.error_code ?? meta.code ?? '').trim().toUpperCase();
      const activeJobId = typeof meta.activeJobId === 'string' ? meta.activeJobId : undefined;

      if (code === 'PREVIEW_REQUIRED' || code === 'PREVIEW_NOT_FOUND' || code === 'PREVIEW_EXPIRED' || code === 'INVALID_PREVIEW') {
        return rebuildFailure('PREVIEW_EXPIRED', '预览已过期或无效，请重新生成预览。', 409);
      }
      if (code === 'PREVIEW_STALE') {
        return rebuildFailure('PREVIEW_EXPIRED', '预览后授权原文或受保护文件已变更，请重新生成预览。', 409);
      }
      if (code === 'CONFLICT_ACTIVE_JOB' || code === 'CONFLICT') {
        return rebuildFailure('CONFLICT', '当前空间已有重整任务正在执行，请查看当前进度。', 409, undefined, {
          activeJobId,
        });
      }
      if (code === 'CONCURRENT_WRITE_CONFLICT') {
        return rebuildFailure('CONFLICT', '重整期间检测到空间发生并发写入或撤回，已中止切换以保护新数据。', 409);
      }
      if (code === 'JOB_NOT_FOUND') {
        return rebuildFailure('JOB_NOT_FOUND', '未找到对应的重整任务。', 404);
      }
      if (code === 'ROLLBACK_UNAVAILABLE' || code === 'ALREADY_ROLLED_BACK' || code === 'BACKUP_NOT_FOUND') {
        return rebuildFailure('ROLLBACK_UNAVAILABLE', '该任务当前不可回滚或回滚快照已失效。', 409);
      }
      if (code === 'ROLLBACK_CONFLICT_NEW_DATA') {
        return rebuildFailure('ROLLBACK_UNAVAILABLE', '重整完成后已有新对话或新摘要写入，已中止回滚以保护新增数据。', 409);
      }
      if (code === 'BACKUP_CORRUPTED') {
        return rebuildFailure('ROLLBACK_UNAVAILABLE', '回滚备份校验失败，已中止回滚，原文件未修改。', 409);
      }
      if (code === 'REMOTE_MODEL_DISABLED') {
        return rebuildFailure(
          'REMOTE_MODEL_DISABLED',
          '当前空间的远端模型重提未获服务端授权，已拒绝调用远端模型。',
          403,
        );
      }
      if (code === 'MODEL_UNCONFIGURED') {
        return rebuildFailure(
          'MODEL_UNCONFIGURED',
          '当前空间未配置可用的摘要模型，未触发真实模型调用。',
          503,
        );
      }
      if (code === 'REAL_MODEL_DISABLED') {
        return rebuildFailure(
          'REAL_MODEL_DISABLED',
          '后端未开启真模型重提或缺少模型执行器/显式确认，未触发真实模型调用。',
          503,
        );
      }
      if (code === 'BINDING_MISMATCH' || code === 'HOST_MODEL_UNBOUND' || code === 'HOST_MODEL_DISABLED') {
        return rebuildFailure(
          'BINDING_MISMATCH',
          '模型会话或空间绑定校验失败，已拒绝执行，原记忆未修改。',
          403,
        );
      }
      if (code === 'INVALID_MODEL_OUTPUT' || code === 'UNEXPECTED_TOOL_CALL') {
        return rebuildFailure(
          'INVALID_MODEL_OUTPUT',
          '摘要模型输出格式不符合五字段协议，已中止写入，旧库完好。',
          502,
        );
      }
      if (code === 'MODEL_TIMEOUT') {
        return rebuildFailure(
          'MODEL_TIMEOUT',
          '摘要模型调用超时，已中止本次重整，旧库完好。',
          504,
        );
      }
      if (code === 'MODEL_CANCELLED') {
        return rebuildFailure(
          'MODEL_CANCELLED',
          '摘要模型调用已取消，本次重整未提交，旧库完好。',
          409,
        );
      }
      if (code === 'MODEL_CALL_FAILED' || code === 'MODEL_ADAPTER_ERROR') {
        return rebuildFailure(
          'MODEL_CALL_FAILED',
          '摘要模型调用失败，本次重整未提交，旧库完好。',
          502,
        );
      }
      if (code === 'QUEUE_ONLY_INCOMPLETE' || code === 'QUEUE_ONLY_NOT_COMPLETED') {
        return rebuildFailure(
          'QUEUE_ONLY_NOT_COMPLETED',
          '当前后端处于仅入队模式（queue_only），未调用摘要模型，摘要尚未重新生成。',
          409,
        );
      }
      if (code === 'NO_AUTHORIZED_TURNS') {
        return rebuildFailure(
          'NO_AUTHORIZED_TURNS',
          '当前空间没有可重整的授权对话轮次，已拒绝空重整以保护现有摘要。',
          409,
        );
      }
      if (code === 'SPACE_MISMATCH') {
        return rebuildFailure('CROSS_SPACE_DENIED', '请求空间与服务绑定空间不一致，已拒绝执行。', 403);
      }
      if (code === 'PROTECTED_FILE_CONFLICT') {
        return rebuildFailure('REBUILD_FAILED', '检测到受保护笔记发生并发变更，已中止切换，旧库完好。', 409);
      }
      if (code === 'SHADOW_VALIDATION_FAILED') {
        return rebuildFailure('REBUILD_FAILED', '影子构建校验未通过，旧库未受任何改动。', 422);
      }
      if (code === 'SWAP_FAILED_ROLLED_BACK') {
        return rebuildFailure('REBUILD_FAILED', '原子切换出现磁盘异常并已自动回滚，旧库已恢复。', 500);
      }
      if (code === 'PARTIAL_REBUILD_FORBIDDEN') {
        return rebuildFailure('INVALID_REQUEST', '禁止部分会话或截断时间重整，仅允许整空间受保护重整。', 400);
      }
      if (code === 'FORBIDDEN_MODE' || code === 'FORBIDDEN_PARAMETER' || code === 'FORBIDDEN_ACTION') {
        return rebuildFailure('FORBIDDEN', '请求包含后端禁止的模式或参数，已拒绝执行。', 403);
      }
      if (code === 'INVALID_ACTION' || code === 'INVALID_REQUEST') {
        return rebuildFailure('INVALID_REQUEST', '请求参数无效，已拒绝执行。', 400);
      }
      if (status === 409) {
        return rebuildFailure('CONFLICT', '当前空间已有重整任务正在执行，请查看当前进度。', 409, undefined, {
          activeJobId,
        });
      }
      if (status === 404) {
        return rebuildFailure(
          'REEXTRACT_UNSUPPORTED',
          '当前空间的 ReMe 服务尚未加载 direct_reextract 接口，请确认当前空间连接的是支持直接重整的 Steno 后端。',
          501,
        );
      }
      if (status === 401 || status === 403) {
        return rebuildFailure('FORBIDDEN', '记忆服务拒绝了本次写操作，请检查空间权限。', status);
      }
      if (status === 503 || status === 0) {
        return rebuildFailure('UNAVAILABLE', '记忆服务暂时无响应，请稍后重试。', 503);
      }
      const fallbackStatus = status >= 400 && status <= 599 ? status : 500;
      return rebuildFailure('UNAVAILABLE', '摘要重整执行失败，请稍后重试。', fallbackStatus);
    },
  };
}

/**
 * Pure host-side security + direct-backend gateway logic.
 */
export function createConnectedRebuildGateway({
  ctx,
  registry,
  adapter = null,
  adapterOptions = {},
  requireOwnerPrincipal = true,
  verifyHealth = true,
  env = process.env,
  timeoutMs = 30000,
  onSpaceMutated = null,
  detectModelReady = null,
  canarySpaces = undefined,
} = {}) {
  const canaryAllowlist = (() => {
    const raw = canarySpaces !== undefined ? canarySpaces : env?.STENO_DIRECT_CANARY_SPACES;
    if (raw instanceof Set) return raw.size ? new Set([...raw].map((s) => String(s).trim()).filter(Boolean)) : null;
    if (Array.isArray(raw)) {
      const cleaned = raw.map((s) => String(s).trim()).filter(Boolean);
      return cleaned.length ? new Set(cleaned) : null;
    }
    if (typeof raw === 'string' && raw.trim()) {
      const cleaned = raw.split(',').map((s) => s.trim()).filter(Boolean);
      return cleaned.length ? new Set(cleaned) : null;
    }
    return null; // null = no canary restriction (all eligible spaces allowed)
  })();
  const resolvedAdapter = adapter || createDirectBackendAdapter({
    backendMode: env.STENO_REBUILD_BACKEND_MODE || undefined,
    endpointMode: env.STENO_REBUILD_ENDPOINT_MODE || undefined,
    allowLegacyFallback: /^(1|true|yes)$/i.test(String(env.STENO_REBUILD_ALLOW_LEGACY_FALLBACK || '')),
    ...adapterOptions,
  });

  const previewBindings = new Map();
  const jobBindings = new Map();
  const protocolCache = new Map(); // space.id -> 'direct' | 'legacy'
  const notifiedTerminalJobs = new Set();

  function assertOwner(invocationContext) {
    if (!requireOwnerPrincipal) return null;
    const principalKind = invocationContext?.invocation?.peer?.principal?.kind;
    if (principalKind !== 'owner') {
      return rebuildFailure('FORBIDDEN', '仅宿主所有者可执行摘要重整。', 403, 'permission');
    }
    return null;
  }

  function evaluateModelConfigured(space) {
    if (typeof detectModelReady === 'function') {
      return Boolean(detectModelReady(space, env, ctx));
    }
    if (space.managed) {
      return Boolean(
        space.backend?.llmConfigured ??
          (env.LLM_API_KEY?.trim() || env.LLM_BASE_URL?.trim() || env.LLM_BACKEND === 'ollama'),
      );
    }
    return space.llmConfigured !== false;
  }

  function resolveSessionAndSpace(
    sessionId,
    expectedSpaceId,
    { ownerSelection = false, requireWritable = true, requireReady = true, requireModel = false } = {},
  ) {
    if (!registry || typeof registry.route !== 'function' || typeof registry.get !== 'function') {
      return { error: rebuildFailure('UNAVAILABLE', '记忆空间注册表未就绪。', 503) };
    }
    const sessions = ctx?.sessions;
    const session = typeof sessions?.get === 'function' ? sessions.get(sessionId) : null;
    if (
      !session ||
      session.id !== sessionId ||
      !session.header ||
      (session.header.id !== undefined && session.header.id !== sessionId)
    ) {
      return {
        error: rebuildFailure(
          'SESSION_UNAVAILABLE',
          '会话未在宿主登记或已失效，无法确定可写空间。',
          403,
          'sessionId',
        ),
      };
    }
    if (session.header.origin === 'subagent' || Number(session.header.delegationDepth || 0) > 0) {
      return {
        error: rebuildFailure('FORBIDDEN', '子代理或委派会话禁止触发摘要重整。', 403, 'sessionId'),
      };
    }

    let space;
    try {
      space = registry.route(session);
    } catch {
      return { error: rebuildFailure('SESSION_UNAVAILABLE', '当前会话未绑定可用记忆空间。', 403, 'sessionId') };
    }

    if (!space || typeof space.id !== 'string' || !space.id) {
      return { error: rebuildFailure('SESSION_UNAVAILABLE', '当前会话未绑定可用记忆空间。', 403, 'sessionId') };
    }

    let current;
    try {
      current = registry.get(space.id);
    } catch {
      current = null;
    }
    if (current !== space) {
      return { error: rebuildFailure('SPACE_BINDING_CHANGED', '空间绑定已更新，请刷新后重试。', 409) };
    }

    const sourceSpace = space;
    if (ownerSelection && expectedSpaceId && expectedSpaceId !== space.id && !space.revoked) {
      let target;
      try { target = registry.get(expectedSpaceId); } catch { target = null; }
      if (target?.managed === true && target.id === expectedSpaceId && !space.revoked) space = target;
    }
    if (expectedSpaceId && expectedSpaceId !== space.id) {
      return {
        error: rebuildFailure(
          'CROSS_SPACE_DENIED',
          '仅限当前会话绑定的可写空间，禁止跨空间操作。',
          403,
          'expectedSpaceId',
        ),
      };
    }

    const canaryAllowed = !canaryAllowlist || canaryAllowlist.has(space.id);
    const writable =
      space.enableWriteTools !== false &&
      space.readOnly !== true &&
      space.rebuildEnabled !== false &&
      space.writable !== false &&
      canaryAllowed;
    if (requireWritable && !writable) {
      return {
        error: rebuildFailure(
          'FORBIDDEN',
          !canaryAllowed
            ? '当前空间尚未开启直写重整灰度，已拒绝执行。'
            : '当前空间为只读状态，禁止执行摘要重整。',
          403,
          !canaryAllowed ? 'canary' : 'permission',
        ),
      };
    }

    const llmConfigured = evaluateModelConfigured(space);

    let unavailableReason = '';
    let spaceStatus = 'ready';
    if (space.invalidConfig) {
      spaceStatus = 'invalid_config';
      unavailableReason = '当前记忆库配置无效，请先修复配置。';
    } else if (space.starting) {
      spaceStatus = 'starting';
      unavailableReason = '当前记忆库正在启动，请稍候就绪后再试。';
    } else if (space.paused) {
      spaceStatus = 'paused';
      unavailableReason = '当前独立记忆库已暂停，暂不可整理。';
    } else if (space.revoked || space.fault || space.unreachable) {
      spaceStatus = 'offline';
      unavailableReason = '当前记忆库服务暂不可用。';
    } else if (!isLoopbackEndpoint(space.endpoint)) {
      spaceStatus = 'invalid_config';
      unavailableReason = '记忆空间端点不在本机白名单内。';
    } else {
      try {
        space.assertAvailable?.();
      } catch {
        spaceStatus = 'offline';
        unavailableReason = '当前记忆库后台进程未就绪。';
      }
    }

    if (requireReady) {
      if (spaceStatus === 'paused') {
        return { error: rebuildFailure('SPACE_PAUSED', unavailableReason, 409) };
      }
      if (spaceStatus !== 'ready') {
        return { error: rebuildFailure('SPACE_NOT_READY', unavailableReason, 503) };
      }
    }

    if (requireModel && !llmConfigured) {
      return {
        error: rebuildFailure('MODEL_UNCONFIGURED', '当前空间未配置摘要模型，暂不可执行重整。', 503),
      };
    }

    return {
      session, sourceSpace,
      space,
      writable,
      ready: spaceStatus === 'ready',
      spaceStatus,
      llmConfigured,
      unavailableReason,
    };
  }

  function verifyUnchangedBinding(session, space, sourceSpace) {
    try {
      return (
        !space.revoked &&
        ctx?.sessions?.get?.(session.id) === session &&
        registry.route(session) === sourceSpace && !sourceSpace.revoked &&
        registry.get(sourceSpace.id) === sourceSpace &&
        (space === sourceSpace || space.managed === true) &&
        registry.get(space.id) === space
      );
    } catch {
      return false;
    }
  }

  function notifyMutationIfNeeded(space, action, data) {
    if (!data) return;
    const isCompletedRealRebuild =
      data.status === 'completed' && data.queueOnly !== true && data.completedRebuild === true;
    const isRolledBack = data.status === 'rolled_back';
    if (!isCompletedRealRebuild && !isRolledBack) return;

    const dedupeKey = `${space.id}:${data.jobId || action}:${data.status}`;
    if (notifiedTerminalJobs.has(dedupeKey)) return;
    rememberBoundedSet(notifiedTerminalJobs, dedupeKey);

    try {
      if (typeof onSpaceMutated === 'function') {
        onSpaceMutated({ spaceId: space.id, action, jobId: data.jobId, status: data.status });
      }
    } catch { /* cache eviction must never break RPC response */ }

    try {
      ctx?.emit?.('steno/space-mutated', { spaceId: space.id, action, jobId: data.jobId, status: data.status });
    } catch { /* ignore listener errors */ }
  }

  async function dispatchBackend(action, validated, space, signal) {
    const mode = resolvedAdapter.endpointMode || 'auto';
    const initialKind =
      mode === 'legacy'
        ? 'legacy'
        : mode === 'direct'
          ? 'direct'
          : protocolCache.get(space.id) || 'direct';

    const jobName = resolvedAdapter.jobFor(action, initialKind);
    const payload = resolvedAdapter.buildPayload(action, validated, space, initialKind);
    let response = await space.client.request(jobName, payload, space, space.requestTimeoutMs || timeoutMs, signal);

    if (
      mode === 'auto' &&
      initialKind === 'direct' &&
      resolvedAdapter.allowLegacyFallback &&
      response &&
      response.ok !== true &&
      Number(response.status) === 404
    ) {
      const legacyJob = resolvedAdapter.jobFor(action, 'legacy');
      const legacyPayload = resolvedAdapter.buildPayload(action, validated, space, 'legacy');
      const legacyResponse = await space.client.request(
        legacyJob,
        legacyPayload,
        space,
        space.requestTimeoutMs || timeoutMs,
        signal,
      );
      if (legacyResponse && Number(legacyResponse.status) !== 404) {
        rememberBounded(protocolCache, space.id, 'legacy');
        return { response: legacyResponse, protocolKind: 'legacy' };
      }
    }

    if (response && response.ok === true && mode === 'auto') {
      rememberBounded(protocolCache, space.id, initialKind);
    }
    return { response, protocolKind: initialKind };
  }

  return {
    adapter: resolvedAdapter,

    async capability(input, invocationContext = {}) {
      const denied = assertOwner(invocationContext);
      if (denied) return denied;

      const keyErr = assertAllowlistedKeys(input, ALLOWED_CAPABILITY_KEYS);
      if (keyErr) return keyErr;
      if (input.ownerSelection !== undefined && typeof input.ownerSelection !== 'boolean') {
        return rebuildFailure('INVALID_REQUEST', '指定空间开关必须为布尔值。', 400, 'ownerSelection');
      }
      if (input.ownerSelection && invocationContext?.invocation?.peer?.principal?.kind !== 'owner') {
        return rebuildFailure('FORBIDDEN', '仅宿主所有者可以指定目标空间。', 403, 'permission');
      }
      if (input.ownerSelection && !input.expectedSpaceId) {
        return rebuildFailure('INVALID_REQUEST', '指定空间需要明确的目标标识。', 400, 'expectedSpaceId');
      }

      const sessionId = validateSessionId(input.sessionId);
      if (!sessionId) {
        return rebuildFailure('INVALID_REQUEST', '缺少有效的会话标识。', 400, 'sessionId');
      }
      if (input.expectedSpaceId !== undefined) {
        if (typeof input.expectedSpaceId !== 'string' || !SAFE_SPACE_ID_PATTERN.test(input.expectedSpaceId)) {
          return rebuildFailure('INVALID_REQUEST', '无效的空间标识格式。', 400, 'expectedSpaceId');
        }
      }

      const resolved = resolveSessionAndSpace(sessionId, input.ownerSelection === true ? input.expectedSpaceId : undefined, {
        ownerSelection: input.ownerSelection === true && invocationContext?.invocation?.peer?.principal?.kind === 'owner',
        requireWritable: false,
        requireReady: false,
        requireModel: false,
      });
      if (resolved.error) return resolved.error;

      const { space, writable, ready, spaceStatus, llmConfigured, unavailableReason } = resolved;
      const matchesExpected = !input.expectedSpaceId || input.expectedSpaceId === space.id;
      return {
        ok: true,
        status: 200,
        data: {
          sessionId,
          boundSpaceId: space.id,
          ownerSelection: input.ownerSelection === true && invocationContext?.invocation?.peer?.principal?.kind === 'owner',
          spaceLabel: safeSpaceLabel(space),
          writable,
          ready,
          spaceStatus,
          llmConfigured,
          requiresModelConfirmation: true,
          backendMode: resolvedAdapter.backendMode,
          canRebuild: Boolean(matchesExpected && writable && ready && llmConfigured),
          reason: !matchesExpected
            ? '仅限当前会话绑定的可写空间，禁止跨空间整理。'
            : !writable
              ? '当前无写入权限，仅允许只读查看。'
              : !ready
                ? unavailableReason
                : !llmConfigured
                  ? '当前空间未配置摘要模型，暂不可重新整理摘要。'
                  : '',
        },
      };
    },

    async rebuild(input, invocationContext = {}, signal) {
      const denied = assertOwner(invocationContext);
      if (denied) return denied;

      const keyErr = assertAllowlistedKeys(input, ALLOWED_REBUILD_KEYS);
      if (keyErr) return keyErr;
      if (input.ownerSelection !== undefined && typeof input.ownerSelection !== 'boolean') {
        return rebuildFailure('INVALID_REQUEST', '指定空间开关必须为布尔值。', 400, 'ownerSelection');
      }
      if (input.ownerSelection && invocationContext?.invocation?.peer?.principal?.kind !== 'owner') {
        return rebuildFailure('FORBIDDEN', '仅宿主所有者可以指定目标空间。', 403, 'permission');
      }
      if (input.ownerSelection && !input.expectedSpaceId) {
        return rebuildFailure('INVALID_REQUEST', '指定空间需要明确的目标标识。', 400, 'expectedSpaceId');
      }

      const sessionId = validateSessionId(input.sessionId);
      if (!sessionId) {
        return rebuildFailure('INVALID_REQUEST', '缺少有效的会话标识。', 400, 'sessionId');
      }

      const action = input.action;
      if (typeof action !== 'string' || !ALLOWED_ACTIONS.has(action)) {
        return rebuildFailure('INVALID_REQUEST', '不支持的重整动作。', 400, 'action');
      }

      let expectedSpaceId;
      if (input.expectedSpaceId !== undefined) {
        if (typeof input.expectedSpaceId !== 'string' || !SAFE_SPACE_ID_PATTERN.test(input.expectedSpaceId)) {
          return rebuildFailure('INVALID_REQUEST', '无效的空间标识格式。', 400, 'expectedSpaceId');
        }
        expectedSpaceId = input.expectedSpaceId;
      }

      let previewId;
      let confirmRealModel = false;
      let idempotencyKey;
      if (action === 'start') {
        previewId = validateOpaqueId(input.previewId);
        if (!previewId) {
          return rebuildFailure('INVALID_REQUEST', '启动重整必须提供有效的 previewId。', 400, 'previewId');
        }
        if (input.confirmRealModel !== true) {
          return rebuildFailure(
            'MODEL_CONFIRMATION_REQUIRED',
            '必须显式确认调用摘要模型（confirmRealModel: true）后才可执行摘要重整。',
            400,
            'confirmRealModel',
          );
        }
        confirmRealModel = true;
        if (input.idempotencyKey !== undefined) {
          idempotencyKey = validateOpaqueId(input.idempotencyKey);
          if (!idempotencyKey) {
            return rebuildFailure('INVALID_REQUEST', '无效的 idempotencyKey 格式。', 400, 'idempotencyKey');
          }
        }
      } else {
        if (input.previewId !== undefined) {
          return rebuildFailure('INVALID_REQUEST', '当前操作不允许传入 previewId。', 400, 'previewId');
        }
        if (input.confirmRealModel !== undefined) {
          return rebuildFailure('INVALID_REQUEST', '当前操作不允许传入 confirmRealModel。', 400, 'confirmRealModel');
        }
        if (input.idempotencyKey !== undefined) {
          return rebuildFailure('INVALID_REQUEST', '当前操作不允许传入 idempotencyKey。', 400, 'idempotencyKey');
        }
      }

      let jobId;
      if (action === 'rollback') {
        jobId = validateOpaqueId(input.jobId);
        if (!jobId) {
          return rebuildFailure('INVALID_REQUEST', '回滚操作必须提供有效的 jobId。', 400, 'jobId');
        }
      } else if (action === 'status' && input.jobId !== undefined) {
        jobId = validateOpaqueId(input.jobId);
        if (!jobId) {
          return rebuildFailure('INVALID_REQUEST', '无效的 jobId 格式。', 400, 'jobId');
        }
      } else if (action !== 'status' && input.jobId !== undefined) {
        return rebuildFailure('INVALID_REQUEST', '当前操作不允许传入 jobId。', 400, 'jobId');
      }

      const resolved = resolveSessionAndSpace(sessionId, expectedSpaceId, {
        ownerSelection: input.ownerSelection === true && invocationContext?.invocation?.peer?.principal?.kind === 'owner',
        requireWritable: true,
        requireReady: true,
        requireModel: action === 'start',
      });
      if (resolved.error) return resolved.error;
      const { session, space } = resolved;

      // Cross-space previewId / jobId replay protection
      if (action === 'start' && previewBindings.has(previewId)) {
        const record = previewBindings.get(previewId);
        if (record.spaceId !== space.id) {
          return rebuildFailure('CROSS_SPACE_DENIED', '预览不属于当前会话空间，已拒绝执行。', 403, 'previewId');
        }
        if (record.modelErrorCode === 'REMOTE_MODEL_DISABLED') {
          return rebuildFailure(
            'REMOTE_MODEL_DISABLED',
            '当前空间的远端模型重提未获服务端授权，已拒绝调用远端模型。',
            403,
            'previewId',
          );
        }
        if (record.queueOnly) {
          return rebuildFailure(
            'REAL_MODEL_DISABLED',
            '该预览来自仅入队模式（queue_only），未启用摘要模型，禁止假报完成。',
            409,
            'previewId',
          );
        }
      }
      if ((action === 'status' || action === 'rollback') && jobId && jobBindings.has(jobId)) {
        const record = jobBindings.get(jobId);
        if (record.spaceId !== space.id) {
          return rebuildFailure('CROSS_SPACE_DENIED', '任务标识不属于当前会话空间，已拒绝访问。', 403, 'jobId');
        }
      }

      if (verifyHealth && typeof space.check === 'function' && (action === 'preview' || action === 'start' || action === 'rollback')) {
        try {
          await space.check(signal);
        } catch {
          return rebuildFailure('SPACE_NOT_READY', '记忆服务健康检查未通过，暂不可整理。', 503);
        }
        if (!verifyUnchangedBinding(session, space, resolved.sourceSpace)) {
          return rebuildFailure('SPACE_BINDING_CHANGED', '空间绑定在校验期间发生变化，请刷新后重试。', 409);
        }
      }

      if (typeof space.client?.request !== 'function') {
        return rebuildFailure('UNAVAILABLE', '记忆服务客户端不可用。', 503);
      }

      let dispatched;
      try {
        dispatched = await dispatchBackend(
          action,
          { previewId, jobId, confirmRealModel, idempotencyKey },
          space,
          signal,
        );
      } catch {
        return rebuildFailure('UNAVAILABLE', '记忆服务无响应，请稍后重试。', 503);
      }

      if (!verifyUnchangedBinding(session, space, resolved.sourceSpace)) {
        return rebuildFailure('SPACE_BINDING_CHANGED', '空间绑定或配置已变化，请刷新后重试。', 409);
      }

      const { response, protocolKind } = dispatched;
      if (!response || response.ok !== true) {
        return resolvedAdapter.mapBackendError(response);
      }

      const data = resolvedAdapter.normalizeResponse(action, response, space, protocolKind);

      // Verify backend-reported spaceId matches trusted space.id (fail-closed)
      const returnedSpaceId = response.metadata?.spaceId;
      if (typeof returnedSpaceId === 'string' && returnedSpaceId && returnedSpaceId !== space.id) {
        return rebuildFailure('CROSS_SPACE_DENIED', '后端返回的空间标识与当前会话空间不匹配，已拦截。', 403);
      }

      if (action === 'preview' && data.previewId) {
        rememberBounded(previewBindings, data.previewId, {
          spaceId: space.id,
          sessionId,
          queueOnly: Boolean(data.queueOnly),
          modelErrorCode: data.modelErrorCode || '',
          createdAt: Date.now(),
        });
      }
      if (data.jobId) {
        rememberBounded(jobBindings, data.jobId, { spaceId: space.id, updatedAt: Date.now() });
      }

      notifyMutationIfNeeded(space, action, data);
      return { ok: true, status: 200, data };
    },
  };
}

async function resolveProtocol() {
  try {
    return await import('@deepseek-ai/dsh-typert-protocol');
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND' || !process.resourcesPath) throw error;
    return import(
      pathToFileURL(
        join(process.resourcesPath, 'app.asar/dsh/node_modules/@deepseek-ai/dsh-typert-protocol/lib/index.js'),
      ).href,
    );
  }
}

/**
 * Idempotently mount `stenoRebuild` TypertRemoteService on DSH host.
 * Safe to invoke from both root `index.mjs` and nested `plugins/dsh-steno-plugin/package/index.mjs`:
 * registers once per `ctx` and shares the trusted `registry` & `onSpaceMutated` callback.
 */
export async function mountConnectedRebuildGateway(ctx, registry, options = {}) {
  if (!ctx || typeof ctx.plugin !== 'function') {
    throw new Error('Cannot mount stenoRebuild without ctx.plugin');
  }
  if (MOUNTED_CONTEXTS.has(ctx)) {
    return { alreadyMounted: true, serviceName: REBUILD_SERVICE_NAME };
  }

  const { TypertRemoteService, Remote } = options.protocol ?? (await resolveProtocol());
  const logic = createConnectedRebuildGateway({ ctx, registry, ...options });
  const initializers = [];

  class StenoDirectRebuildGateway extends TypertRemoteService {
    constructor(context) {
      super(context, REBUILD_SERVICE_NAME);
      for (const initialize of initializers) initialize.call(this);
    }

    capability(input) {
      return logic.capability(input, this.ctx);
    }

    rebuild(input) {
      return logic.rebuild(input, this.ctx);
    }
  }

  for (const method of REBUILD_REMOTE_METHODS) {
    Remote(method)(StenoDirectRebuildGateway.prototype[method], {
      kind: 'method',
      name: method,
      static: false,
      private: false,
      addInitializer: (initialize) => initializers.push(initialize),
    });
  }

  MOUNTED_CONTEXTS.add(ctx);
  try {
    await ctx.plugin(StenoDirectRebuildGateway);
  } catch (error) {
    MOUNTED_CONTEXTS.delete(ctx);
    throw error;
  }
  return { logic, serviceName: REBUILD_SERVICE_NAME, alreadyMounted: false };
}
