/**
 * Host-side entry for @local/dsh-memory-panel 0.3.2 (merged + cached catalog).
 *
 * The unified package reads the live SpaceRegistry on every RPC.
 * Standalone installations can still use a legacy router.
 *
 * Three-tier configuration resolution (zero hardcoded machine-local paths):
 *   1. Explicit plugin config (`config.routerFile` / `config.hotDir` via DSH Settings UI)
 *   2. Environment variables (`STENO_ROUTER_FILE` / `STENO_HOT_DIR`)
 *   3. Convention directory auto-discovery (read-only probe under `ctx.baseDir`
 *      and `os.homedir()`, e.g. `<profile>/steno/router.cjs` and `<profile>/steno/hot`)
 *   When none are found, returns a clear read-only 503 missing-configuration error
 *   without crashing, guessing arbitrary paths, or writing to disk.
 *
 * Strict read-only boundary:
 *   - Requires explicit user space selection on every space-scoped call.
 *   - Only calls the selected loopback service, with its own credentials.
 *   - Only forwards read jobs: list / load / search / health_check / status.
 *   - Serves lightweight directory metadata (`catalog`) and cacheable summaries
 *     (`overview`) from verified local memory directories AFTER backend `list`
 *     authorization, NEVER looping per-note RPCs or sending full note bodies in
 *     catalog responses.
 *   - Reads published hot-layer JSON pools from disk (read-only).
 *   - NEVER writes sessions/notes/cache files to disk, NEVER runs auto_memory
 *     or auto_dream, and NEVER registers agent tools.
 */
import { createHash } from 'node:crypto'
import { existsSync, lstatSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { lstat, open } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { homedir as osHomedir } from 'node:os'
import { join, relative, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'

export const name = 'dsh-memory-panel'
export const inject = []
export const version = '0.3.2'

const allowedJobs = Object.freeze(['list', 'load', 'search', 'health_check', 'status'])
// A frozen Set is still mutable. Never let external references change the gate.
export const READ_JOBS = new Set(allowedJobs)
export const REMOTE_METHODS = Object.freeze([
  'spaces',
  'list',
  'load',
  'search',
  'diagnostics',
  'hot',
  'catalog',
  'overview',
])

const TEXT_FILE_PATTERN = /\.(md|markdown|txt|ya?ml)$/i
const LEGACY_RESERVED_PATTERN = /^(control|queue|hot)(\/|$)/i
const INTERNAL_PRIVATE_DIR_PATTERN = /^(metadata|mem_session|session)(\/|$)/i
const DIRECT_MEMORY_INTERNAL_PATTERN =
  /(^|\/)direct_memory\/(backups|shadow|jobs|previews|queue|locks|vector_backups|vector_migrations)(\/|$)/i
const TEMP_ARTIFACT_SEGMENT_PATTERN = /(^\.|\.(tmp|bakblob|lock)$)/i
const REQUEST_TIMEOUT_MS = 30000
const LIST_LIMIT = 5000
const MAX_CATALOG_FILE_BYTES = 2 * 1024 * 1024
const CATALOG_SCAN_CONCURRENCY = 24
const MAX_HOST_CACHE_SPACES = 16
const MAX_DELTA_HISTORY = 16
const BUCKET_UNKNOWN = '根'

function isLoopbackEndpoint(endpoint) {
  const port = typeof endpoint === 'string' && /^http:\/\/127\.0\.0\.1:([1-9]\d{0,4})$/.exec(endpoint)?.[1]
  return Boolean(port) && Number(port) <= 65535
}

const MISSING_ROUTER_MSG =
  '未配置分区路由文件（请在 DSH 插件设置中填写 routerFile、设置环境变量 STENO_ROUTER_FILE，或放置于约定目录 <profile>/steno/router.cjs）'
const MISSING_HOT_DIR_MSG =
  '未配置热层目录（请在 DSH 插件设置中填写 hotDir、设置环境变量 STENO_HOT_DIR，或放置于约定目录 <profile>/steno/hot）'

function failure(error, status = 0) {
  return { ok: false, status, answer: '', metadata: {}, error: String(error) }
}

function isExistingFile(filePath) {
  try {
    return existsSync(filePath) && statSync(filePath).isFile()
  } catch {
    return false
  }
}

function isHotLayerDir(dirPath) {
  try {
    if (!existsSync(dirPath) || !statSync(dirPath).isDirectory()) return false
    return isExistingFile(join(dirPath, 'public.json')) || isExistingFile(join(dirPath, 'pools', 'persona.json'))
  } catch {
    return false
  }
}

async function hostModule(packageName) {
  try {
    return await import('@deepseek-ai/' + packageName)
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND' || !process.resourcesPath) throw error
    return import(
      pathToFileURL(join(process.resourcesPath, 'app.asar/dsh/node_modules/@deepseek-ai', packageName, 'lib/index.js'))
        .href
    )
  }
}

let Schemastery = null
try {
  const mod = await hostModule('schemastery')
  Schemastery = mod?.default || mod
} catch {
  Schemastery = null
}

function buildConfigSchema() {
  const pluginDesc = 'DSH 记忆侧栏只读网关配置（严格只读，不触发会话写入、自动记忆或梦境任务）'
  const routerDesc =
    '分区路由脚本路径（router.cjs）；留空时依次尝试环境变量 STENO_ROUTER_FILE 与约定目录（<profile>/steno/router.cjs）自动发现'
  const hotDesc =
    '热层只读目录（含 public.json 与 pools/）；留空时依次尝试环境变量 STENO_HOT_DIR 与约定目录（<profile>/steno/hot）自动发现'

  if (Schemastery && typeof Schemastery.object === 'function') {
    const strField = (desc) => {
      const field = Schemastery.string().default('').description(desc)
      return typeof field.volatile === 'function' ? field.volatile() : field
    }
    return Schemastery.object({
      routerFile: strField(routerDesc),
      hotDir: strField(hotDesc),
    }).description(pluginDesc)
  }

  // Standalone Cordis/Schemastery-compatible fallback when @deepseek-ai/schemastery is absent.
  const jsonSchema = {
    type: 'object',
    meta: { description: pluginDesc },
    dict: {
      routerFile: { type: 'string', meta: { default: '', description: routerDesc } },
      hotDir: { type: 'string', meta: { default: '', description: hotDesc } },
    },
  }
  const fallback = (input = {}) => ({
    routerFile: typeof input?.routerFile === 'string' ? input.routerFile : '',
    hotDir: typeof input?.hotDir === 'string' ? input.hotDir : '',
  })
  fallback.type = 'object'
  fallback.dict = jsonSchema.dict
  fallback.meta = jsonSchema.meta
  fallback.toJSON = () => jsonSchema
  return fallback
}

export const Config = buildConfigSchema()
export const schema = Config

function readCtxBaseDir(ctx) {
  try {
    if (typeof ctx?.get === 'function') {
      const fromGet = ctx.get('baseDir')
      if (typeof fromGet === 'string' && fromGet.trim()) return fromGet.trim()
    }
    if (typeof ctx?.baseDir === 'string' && ctx.baseDir.trim()) return ctx.baseDir.trim()
  } catch {
    // Cordis 4.x strict proxy throws on uninjected property access
  }
  return ''
}

export function conventionBaseDirs(ctx, options = {}) {
  const dirs = []
  const pushUnique = (dir) => {
    if (typeof dir === 'string' && dir.trim() && !dirs.includes(dir)) dirs.push(dir)
  }
  const baseDir = readCtxBaseDir(ctx)
  if (baseDir) {
    pushUnique(join(baseDir, 'steno'))
    pushUnique(join(baseDir, '.steno'))
  }
  let home = ''
  if (typeof options.homedir === 'string') {
    home = options.homedir.trim()
  } else {
    try {
      home = osHomedir()
    } catch {
      home = ''
    }
  }
  if (home) {
    pushUnique(join(home, '.dsh', 'profiles', 'desktop', 'steno'))
    pushUnique(join(home, '.dsh', 'steno'))
    pushUnique(join(home, '.steno'))
  }
  return dirs
}

function discoverConventionRouter(baseDirs) {
  for (const base of baseDirs) {
    for (const candidate of [join(base, 'router.cjs'), join(base, 'reme-spaces', 'router.cjs')]) {
      if (isExistingFile(candidate)) return candidate
    }
  }
  return ''
}

function discoverConventionHotDir(baseDirs) {
  for (const base of baseDirs) {
    for (const candidate of [join(base, 'hot'), join(base, 'hot', 'content'), join(base, 'content')]) {
      if (isHotLayerDir(candidate)) return candidate
    }
  }
  return ''
}

export function resolvePluginConfig(config = {}, env = process.env, ctx = undefined, options = {}) {
  const read = (value) => {
    const raw = typeof value?.get === 'function' ? value.get() : value
    return typeof raw === 'string' ? raw.trim() : ''
  }
  const cfgRouter = read(config?.routerFile)
  const cfgHot = read(config?.hotDir)
  const envRouter = typeof env?.STENO_ROUTER_FILE === 'string' ? env.STENO_ROUTER_FILE.trim() : ''
  const envHot = typeof env?.STENO_HOT_DIR === 'string' ? env.STENO_HOT_DIR.trim() : ''

  let routerFile = ''
  let routerSource = 'none'
  let hotDir = ''
  let hotSource = 'none'

  if (cfgRouter) {
    routerFile = cfgRouter
    routerSource = 'config'
  } else if (envRouter) {
    routerFile = envRouter
    routerSource = 'env'
  }

  if (cfgHot) {
    hotDir = cfgHot
    hotSource = 'config'
  } else if (envHot) {
    hotDir = envHot
    hotSource = 'env'
  }

  if (!routerFile || !hotDir) {
    const baseDirs = conventionBaseDirs(ctx, options)
    if (!routerFile) {
      const autoRouter = discoverConventionRouter(baseDirs)
      if (autoRouter) {
        routerFile = autoRouter
        routerSource = 'auto'
      }
    }
    if (!hotDir) {
      const autoHot = discoverConventionHotDir(baseDirs)
      if (autoHot) {
        hotDir = autoHot
        hotSource = 'auto'
      }
    }
  }

  return {
    routerFile,
    hotDir,
    sources: { routerFile: routerSource, hotDir: hotSource },
  }
}

export function isRelativeTextPath(path) {
  return (
    typeof path === 'string' &&
    TEXT_FILE_PATTERN.test(path) &&
    !/[:\\\p{Cc}]/u.test(path) &&
    path.split('/').every((part) => part && part !== '.' && part !== '..')
  )
}

function readHotLayer(directory) {
  if (!directory) return failure(MISSING_HOT_DIR_MSG, 503)
  const root = realpathSync.native(directory)
  if (lstatSync(directory).isSymbolicLink()) throw new Error('热层目录已重定向')
  const files = {}
  const modified = {}
  function read(key, optional = false) {
    const filename = key + '.json'
    const pool = key === 'rules' || key === 'persona'
    const direct = join(root, filename)
    const file = pool && !existsSync(direct) ? join(root, 'pools', filename) : direct
    if (optional && !existsSync(file)) return null
    const stat = lstatSync(file)
    if (relative(file, realpathSync.native(file)) || !stat.isFile() || stat.nlink > 1) {
      throw new Error('热层文件已重定向：' + filename)
    }
    files[key] = file
    modified[key] = stat.mtime.toISOString()
    try {
      return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''))
    } catch {
      throw new Error('无法读取热层 JSON：' + filename)
    }
  }
  const persona = read('persona')
  const rules = read('rules')
  const catalog = read('public', true)
  const facts = Array.isArray(catalog) ? catalog : catalog?.public ?? []
  for (const rows of [persona, rules, facts]) {
    if (!Array.isArray(rows) || rows.some((row) => !row || typeof row !== 'object')) {
      throw new Error('热层数据必须是对象数组')
    }
  }
  return { ok: true, persona, rules, public: facts, release: read('release', true), files, modified }
}

/* ----------------------------------------------------- lightweight catalog */

const WIKI_PATTERN = /\[\[([^\]\n]+?)\]\]/g

function samePath(a, b) {
  return process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b
}

function baseName(path) {
  const at = path.lastIndexOf('/')
  return at === -1 ? path : path.slice(at + 1)
}

function dirName(path) {
  const at = path.lastIndexOf('/')
  return at === -1 ? '' : path.slice(0, at)
}

function stemName(path) {
  const name = baseName(path)
  const at = name.lastIndexOf('.')
  return at <= 0 ? name : name.slice(0, at)
}

function firstSegment(path) {
  const at = path.indexOf('/')
  return at === -1 ? BUCKET_UNKNOWN : path.slice(0, at)
}

function extensionOf(path) {
  const name = baseName(path)
  const at = name.lastIndexOf('.')
  return at <= 0 ? '' : name.slice(at + 1).toLowerCase()
}

function isPlainText(path) {
  const ext = extensionOf(path)
  return ext === 'yaml' || ext === 'yml' || ext === 'txt'
}

function stripCarriage(text) {
  return String(text == null ? '' : text).replace(/\r/g, '')
}

function splitLines(text) {
  const normalized = stripCarriage(text)
  return normalized.length === 0 ? [] : normalized.split('\n')
}

function unquote(text) {
  let value = String(text).trim()
  if (value.length >= 2) {
    const first = value[0]
    const last = value[value.length - 1]
    if ((first === '"' && last === '"') || (first === "'" && last === "'")) value = value.slice(1, -1)
  }
  return value
}

function parseInlineList(text) {
  const value = String(text).trim()
  if (value.length < 2 || value[0] !== '[') return null
  const inner = value.slice(1, -1)
  const items = []
  let buffer = ''
  let quote = ''
  for (const ch of inner) {
    if (quote) {
      if (ch === quote) quote = ''
      else buffer += ch
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (ch === ',') {
      items.push(unquote(buffer))
      buffer = ''
      continue
    }
    buffer += ch
  }
  if (buffer.trim().length) items.push(unquote(buffer))
  return items.filter((item) => item.length > 0)
}

function frontmatterOfLines(lines) {
  if (lines.length === 0 || lines[0].trim() !== '---') return { data: {}, bodyStart: 0 }
  let end = -1
  for (let i = 1; i < lines.length; i += 1) {
    if (lines[i].trim() === '---') {
      end = i
      break
    }
  }
  if (end === -1) return { data: {}, bodyStart: 0 }
  const data = {}
  let key = ''
  for (let i = 1; i < end; i += 1) {
    const line = lines[i]
    if (line.trim().length === 0) continue
    if ((line[0] === ' ' || line[0] === '-') && key) {
      if (line.trim()[0] === '-') {
        if (!Array.isArray(data[key])) data[key] = []
        data[key].push(unquote(line.trim().slice(1)))
      } else if (typeof data[key] === 'string') {
        data[key] = data[key] + ' ' + line.trim()
      }
      continue
    }
    const at = line.indexOf(':')
    if (at <= 0) continue
    key = line.slice(0, at).trim()
    const raw = line.slice(at + 1).trim()
    const list = parseInlineList(raw)
    data[key] = list === null ? unquote(raw) : list
  }
  return { data, bodyStart: end + 1 }
}

function tagListOf(data) {
  const raw = data.memory_tags != null ? data.memory_tags : data.tags != null ? data.tags : []
  const out = []
  const push = (value) => {
    const text = String(value == null ? '' : value).trim()
    if (text.length && out.indexOf(text) === -1) out.push(text)
  }
  if (Array.isArray(raw)) raw.forEach(push)
  else if (typeof raw === 'string') {
    const list = parseInlineList(raw)
    if (list) list.forEach(push)
    else raw.split(',').forEach((item) => push(item))
  }
  return out
}

function noteSummaryFromLines(lines, bodyStart) {
  const collected = []
  for (let i = bodyStart; i < lines.length; i += 1) {
    const line = lines[i].trim()
    if (line.length === 0) continue
    if (line[0] === '#' || line.slice(0, 3) === '---' || line === '---') continue
    collected.push(line.split('**').join('').split('`').join(''))
    if (collected.join(' ').length > 220) break
  }
  const joined = collected.join(' ')
  return joined.length > 220 ? joined.slice(0, 220) + '…' : joined
}

function readableName(slug, description) {
  const text = String(description || '')
    .replace(/\s+/g, ' ')
    .replace(/^['"]+|['"]+$/g, '')
    .trim()
  if (!text) return slug
  if (/^\d{4}-\d{2}-\d{2}$/.test(slug)) return slug
  const sluggy =
    /^codex-[0-9a-f]{12,}/i.test(slug) ||
    (/^\p{ASCII}+$/u.test(slug) && /[-_]/.test(slug) && slug.indexOf(' ') === -1)
  if (!sluggy) return slug
  let first = text.split(/——|。|；|; /)[0].trim()
  if (first.length < 6) first = text
  const typed = first.match(/^[^（(：:「]{1,14}(?:[（(][^）)]*[）)])?\s*[：:]\s*(.+)$/)
  if (typed && typed[1].replace(/[「」"']/g, '').trim().length >= 4) first = typed[1].trim()
  return first.length > 60 ? first.slice(0, 59) + '…' : first
}

function extractWikiLinks(lines) {
  const found = []
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]
    if (line.indexOf('[[') === -1) continue
    WIKI_PATTERN.lastIndex = 0
    let match = WIKI_PATTERN.exec(line)
    while (match) {
      const raw = match[1]
      const pieces = raw.split('|')
      const target = pieces[0].split('#')[0].trim()
      if (target) {
        const alias = pieces.length > 1 ? pieces.slice(1).join('|').trim() : ''
        found.push(alias ? { target, line: i + 1, alias } : { target, line: i + 1 })
      }
      match = WIKI_PATTERN.exec(line)
    }
  }
  return found
}

/**
 * Parse ONLY lightweight catalog metadata from file text.
 * Never returns `text` or `body`.
 */
export function extractNoteMetadata(path, text, statInfo = {}) {
  const lines = splitLines(text)
  const fm = frontmatterOfLines(lines)
  let title = typeof fm.data.name === 'string' && fm.data.name.trim().length ? fm.data.name.trim() : ''
  if (!title && typeof fm.data.title === 'string' && fm.data.title.trim().length) title = fm.data.title.trim()
  if (!title) {
    for (let i = fm.bodyStart; i < lines.length; i += 1) {
      const line = lines[i].trim()
      if (line.slice(0, 1) === '#') {
        title = line.split('#').join('').trim()
        break
      }
      if (line.length && line !== '---') break
    }
  }
  if (!title) title = stemName(path)
  const description = typeof fm.data.description === 'string' ? fm.data.description.trim() : ''
  const kind = typeof fm.data.kind === 'string' ? fm.data.kind.trim() : ''
  const slug = title
  const readable = readableName(slug, description)
  const summary =
    readable !== slug
      ? noteSummaryFromLines(lines, fm.bodyStart) || description
      : description || noteSummaryFromLines(lines, fm.bodyStart)
  const mtimeMs = Number.isFinite(statInfo.mtimeMs) ? Math.trunc(statInfo.mtimeMs) : 0
  const size = Number.isFinite(statInfo.size) ? statInfo.size : Buffer.byteLength(text, 'utf8')
  const tags = tagListOf(fm.data)
  const wikiLinks = extractWikiLinks(lines)

  const item = {
    path,
    bucket: dirName(path) || BUCKET_UNKNOWN,
    title: readable,
    mtimeMs,
    size,
    lineCount: lines.length,
  }
  if (slug !== readable) item.slug = slug
  if (kind) item.kind = kind
  if (tags.length) item.tags = tags
  if (summary) item.summary = summary
  if (wikiLinks.length) item.wikiLinks = wikiLinks
  return item
}

function makeStubMetadata(path, extra = {}) {
  const title = typeof extra.title === 'string' && extra.title.trim() ? extra.title.trim() : stemName(path)
  const item = {
    path,
    bucket: dirName(path) || BUCKET_UNKNOWN,
    group: firstSegment(path),
    title,
    mtimeMs: Number.isFinite(extra.mtimeMs) ? Math.trunc(extra.mtimeMs) : 0,
    size: Number.isFinite(extra.size) ? extra.size : 0,
    lineCount: Number.isFinite(extra.lineCount) ? extra.lineCount : 0,
    plain: isPlainText(path),
    partial: true,
  }
  if (typeof extra.kind === 'string' && extra.kind.trim()) item.kind = extra.kind.trim()
  if (Array.isArray(extra.tags) && extra.tags.length) item.tags = extra.tags.filter((t) => typeof t === 'string' && t)
  if (typeof extra.summary === 'string' && extra.summary.trim()) item.summary = extra.summary.trim()
  if (Array.isArray(extra.wikiLinks) && extra.wikiLinks.length) item.wikiLinks = extra.wikiLinks
  return item
}

function createPathResolver(paths) {
  const known = new Set(paths)
  const byName = new Map()
  for (const path of paths) {
    for (const key of [baseName(path), stemName(path)]) {
      let bucket = byName.get(key)
      if (!bucket) {
        bucket = []
        byName.set(key, bucket)
      }
      bucket.push(path)
    }
  }
  const memo = new Map()
  return (target) => {
    if (memo.has(target)) return memo.get(target)
    const cleaned = String(target || '')
      .replace(/^[.][/]/, '')
      .replace(/^[/]+/, '')
      .trim()
    let hit = ''
    if (known.has(cleaned)) hit = cleaned
    else if (known.has(cleaned + '.md')) hit = cleaned + '.md'
    else if (cleaned.indexOf('/') === -1) {
      const named = byName.get(cleaned) || byName.get(cleaned + '.md')
      if (named && named.length) hit = named[0]
    } else {
      for (const path of paths) {
        if (path.endsWith('/' + cleaned) || path.endsWith('/' + cleaned + '.md')) {
          hit = path
          break
        }
      }
    }
    memo.set(target, hit)
    return hit
  }
}

function buildOverview(files, entriesMap) {
  const bucketMap = new Map()
  const tagMap = new Map()
  const outCount = new Map()
  const backCount = new Map()
  const resolveLink = createPathResolver(files)
  let totalLines = 0
  let totalBytes = 0
  let lastWriteMs = 0
  let edges = 0
  const recentCandidates = []

  for (const path of files) {
    const item = entriesMap.get(path)
    if (!item) continue
    totalLines += item.lineCount || 0
    totalBytes += item.size || 0
    if ((item.mtimeMs || 0) > lastWriteMs) lastWriteMs = item.mtimeMs || 0

    let b = bucketMap.get(item.bucket)
    if (!b) {
      b = { name: item.bucket, group: firstSegment(path), count: 0, last: 0 }
      bucketMap.set(item.bucket, b)
    }
    b.count += 1
    if ((item.mtimeMs || 0) > b.last) b.last = item.mtimeMs || 0

    if (Array.isArray(item.tags)) {
      for (const tag of item.tags) tagMap.set(tag, (tagMap.get(tag) || 0) + 1)
    }

    if (Array.isArray(item.wikiLinks) && item.wikiLinks.length) {
      const seen = new Set()
      let outs = 0
      for (const link of item.wikiLinks) {
        const targetPath = resolveLink(link.target)
        if (!targetPath || targetPath === path) continue
        if (seen.has(targetPath)) continue
        seen.add(targetPath)
        outs += 1
        edges += 1
        backCount.set(targetPath, (backCount.get(targetPath) || 0) + 1)
      }
      if (outs) outCount.set(path, outs)
    }

    recentCandidates.push(item)
  }

  const buckets = Array.from(bucketMap.values()).sort((a, b) =>
    a.group === b.group ? (a.name < b.name ? -1 : a.name > b.name ? 1 : 0) : a.group < b.group ? -1 : 1
  )
  const tagCounts = Array.from(tagMap.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))

  const hubCandidates = []
  for (const path of files) {
    const degree = (outCount.get(path) || 0) + (backCount.get(path) || 0)
    if (degree > 0) {
      const item = entriesMap.get(path)
      hubCandidates.push({ path, title: item ? item.title : stemName(path), degree })
    }
  }
  hubCandidates.sort((a, b) => b.degree - a.degree || (a.path < b.path ? -1 : 1))

  recentCandidates.sort((a, b) => (b.mtimeMs || 0) - (a.mtimeMs || 0))
  const recent = recentCandidates.slice(0, 8).map((item) => ({
    path: item.path,
    title: item.title,
    mtimeMs: item.mtimeMs || 0,
  }))

  return {
    totalFiles: files.length,
    bucketCount: buckets.length,
    tagCount: tagCounts.length,
    lastWriteMs,
    totalLines,
    totalBytes,
    edges,
    buckets,
    tagCounts,
    hubs: hubCandidates.slice(0, 10),
    recent,
  }
}

function resolveMemoryRootCandidates(space, options = {}) {
  const out = []
  const push = (dir) => {
    if (typeof dir === 'string' && dir.trim() && !out.includes(dir.trim())) out.push(dir.trim())
  }
  if (typeof options.memoryDir === 'string' && options.memoryDir.trim()) push(options.memoryDir)
  if (typeof space?.memoryDir === 'string' && space.memoryDir.trim()) push(space.memoryDir)
  if (typeof space?.dataDir === 'string' && space.dataDir.trim()) {
    const dataDir = space.dataDir.trim()
    if (space.legacy) {
      push(dataDir)
    } else if (space.managed === false) {
      // External non-legacy spaces may use either `<dataDir>/memory` or `<dataDir>` directly.
      push(join(dataDir, 'memory'))
      push(dataDir)
    } else {
      push(join(dataDir, 'memory'))
    }
  } else if (typeof space?.root === 'string' && space.root.trim()) {
    push(space.root)
  }
  return out
}

function resolveMemoryRootCandidate(space, options = {}) {
  return resolveMemoryRootCandidates(space, options)[0] || ''
}

function verifyLocalMemoryRoot(candidate) {
  if (!candidate) return ''
  try {
    const resolved = resolve(candidate)
    if (!existsSync(resolved)) return ''
    const info = lstatSync(resolved)
    if (info.isSymbolicLink() || !info.isDirectory()) return ''
    const real = realpathSync.native(resolved)
    if (!samePath(real, resolved)) return ''
    return real
  } catch {
    return ''
  }
}

function candidateMatchesAuthorizedFiles(realRoot, files) {
  const sample = files.slice(0, 3)
  if (!sample.length) {
    return existsSync(join(realRoot, 'digest')) || existsSync(join(realRoot, 'daily'))
  }
  for (const relPath of sample) {
    try {
      const fullPath = join(realRoot, relPath)
      const relCheck = relative(realRoot, resolve(fullPath))
      if (!relCheck || relCheck.startsWith('..') || relCheck.includes('..' + sep)) continue
      const st = lstatSync(fullPath)
      if (!st.isSymbolicLink() && st.isFile() && st.nlink === 1) return true
    } catch {
      // try next sample
    }
  }
  return false
}

function resolveVerifiedLocalMemoryRoot(space, files, options = {}) {
  const candidates = resolveMemoryRootCandidates(space, options)
  const verified = []
  for (const candidate of candidates) {
    const real = verifyLocalMemoryRoot(candidate)
    if (real && !verified.includes(real)) verified.push(real)
  }
  if (!verified.length) return ''
  if (verified.length === 1) {
    // When falling back to `space.root` (legacy router without `dataDir`), confirm
    // the directory actually matches the authorized note paths if any exist.
    if (!space?.dataDir && !space?.memoryDir && !options.memoryDir && files.length > 0) {
      return candidateMatchesAuthorizedFiles(verified[0], files) ? verified[0] : ''
    }
    return verified[0]
  }
  for (const real of verified) {
    if (candidateMatchesAuthorizedFiles(real, files)) return real
  }
  return verified[0]
}

function isDirectDataDirRoot(space, realRoot) {
  if (!realRoot || typeof space?.dataDir !== 'string' || !space.dataDir.trim()) return false
  try {
    return samePath(realRoot, resolve(space.dataDir.trim()))
  } catch {
    return false
  }
}

function computeSpaceFingerprint(space, options = {}) {
  const memoryRoot = resolveMemoryRootCandidate(space, options)
  const payload = JSON.stringify([
    space?.id || '',
    space?.signature || '',
    space?.endpoint || '',
    space?.dataDir || '',
    space?.root || '',
    memoryRoot,
    space?.tokenDigest || '',
    space?.tokenFile || '',
    Boolean(space?.legacy),
  ])
  return createHash('sha256').update(payload).digest('hex').slice(0, 24)
}

async function verifyParentDirs(realRoot, relPath, verifiedDirs) {
  const parts = relPath.split('/')
  let cur = realRoot
  for (let i = 0; i < parts.length - 1; i += 1) {
    cur = join(cur, parts[i])
    if (verifiedDirs.has(cur)) continue
    const st = await lstat(cur)
    if (st.isSymbolicLink() || !st.isDirectory()) throw new Error('Redirected directory segment')
    verifiedDirs.add(cur)
  }
}

async function readBoundedUtf8(fullPath, expectedStat, maxBytes) {
  const handle = await open(fullPath, 'r')
  try {
    const fdStat = await handle.stat()
    if (!fdStat.isFile() || fdStat.nlink !== 1) throw new Error('Invalid linked file')
    const toRead = Math.min(fdStat.size, maxBytes)
    const buf = Buffer.allocUnsafe(toRead)
    let offset = 0
    while (offset < toRead) {
      const { bytesRead } = await handle.read(buf, offset, toRead - offset, offset)
      if (bytesRead <= 0) break
      offset += bytesRead
    }
    const postStat = await lstat(fullPath)
    if (
      postStat.isSymbolicLink() ||
      !postStat.isFile() ||
      postStat.nlink !== 1 ||
      Math.trunc(postStat.mtimeMs) !== Math.trunc(expectedStat.mtimeMs) ||
      postStat.size !== expectedStat.size
    ) {
      throw new Error('File modified during read')
    }
    return buf.subarray(0, offset).toString('utf8')
  } finally {
    await handle.close()
  }
}

function makeStatKey(st) {
  return (
    String(Math.trunc(st.mtimeMs)) +
    ':' +
    String(st.size) +
    ':' +
    String(st.ino || 0) +
    ':' +
    String(Math.trunc(st.ctimeMs || 0))
  )
}

function computeCatalogVersion(fingerprint, files, statKeys) {
  const hash = createHash('sha256')
  hash.update(fingerprint)
  hash.update('\0')
  hash.update(String(files.length))
  for (const path of files) {
    hash.update('\0')
    hash.update(path)
    hash.update('\x1f')
    hash.update(statKeys.get(path) || '')
  }
  return hash.digest('hex').slice(0, 24)
}

export function isInternalPrivatePath(path) {
  if (typeof path !== 'string' || !path) return true
  if (INTERNAL_PRIVATE_DIR_PATTERN.test(path)) return true
  if (DIRECT_MEMORY_INTERNAL_PATTERN.test(path)) return true
  return path.split('/').some((part) => TEMP_ARTIFACT_SEGMENT_PATTERN.test(part))
}

function filterAuthorizedFiles(rawItems, space) {
  const out = []
  const seen = new Set()
  const isLegacy = Boolean(space?.legacy)
  for (const item of Array.isArray(rawItems) ? rawItems : []) {
    if (typeof item !== 'string') continue
    if (!isRelativeTextPath(item)) continue
    if (isInternalPrivatePath(item)) continue
    if (isLegacy && LEGACY_RESERVED_PATTERN.test(item)) continue
    if (seen.has(item)) continue
    seen.add(item)
    out.push(item)
  }
  return out
}

function filterAndSortItems(files, entriesMap, input) {
  const query = typeof input?.query === 'string' ? input.query.trim().toLowerCase() : ''
  const bucket = typeof input?.bucket === 'string' ? input.bucket : ''
  const tag = typeof input?.tag === 'string' ? input.tag : ''
  const sort = typeof input?.sort === 'string' ? input.sort : 'recent'

  const matched = []
  for (const path of files) {
    const item = entriesMap.get(path)
    if (!item) continue
    if (bucket && item.bucket !== bucket) continue
    if (tag && (!Array.isArray(item.tags) || item.tags.indexOf(tag) === -1)) continue
    if (query) {
      const hit =
        item.path.toLowerCase().includes(query) ||
        item.title.toLowerCase().includes(query) ||
        (item.slug && item.slug.toLowerCase().includes(query)) ||
        (item.summary && item.summary.toLowerCase().includes(query)) ||
        (Array.isArray(item.tags) && item.tags.some((t) => t.toLowerCase().includes(query)))
      if (!hit) continue
    }
    matched.push(item)
  }

  if (sort === 'title') {
    matched.sort((a, b) => (a.title < b.title ? -1 : a.title > b.title ? 1 : 0))
  } else if (sort === 'path') {
    matched.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
  } else {
    matched.sort((a, b) => (b.mtimeMs || 0) - (a.mtimeMs || 0))
  }
  return matched
}

export function createGatewayLogic(source, request = fetch, options = {}) {
  const registry = typeof source?.list === 'function' && typeof source?.get === 'function' ? source : null
  const router = registry ? null : source
  const routerError =
    typeof options.routerError === 'string' && options.routerError.trim()
      ? options.routerError.trim()
      : MISSING_ROUTER_MSG
  const timeoutMs =
    Number.isFinite(options.timeoutMs) && options.timeoutMs > 0 ? options.timeoutMs : REQUEST_TIMEOUT_MS
  const maxCatalogSpaces =
    Number.isInteger(options.maxCacheSpaces) && options.maxCacheSpaces > 0
      ? options.maxCacheSpaces
      : MAX_HOST_CACHE_SPACES
  const maxCatalogFileBytes =
    Number.isInteger(options.maxCatalogFileBytes) && options.maxCatalogFileBytes > 0
      ? options.maxCatalogFileBytes
      : MAX_CATALOG_FILE_BYTES

  // Strictly in-memory, space-isolated, LRU-bounded catalog metadata cache.
  // Never stores full note bodies and never writes to disk.
  const catalogCache = new Map()
  const inFlightSync = new Map()
  const cacheMetrics = {
    catalogCalls: 0,
    overviewCalls: 0,
    diskReads: 0,
    statHits: 0,
    unchangedHits: 0,
    deltaHits: 0,
    fullResponses: 0,
    evictions: 0,
    coalescedHits: 0,
  }

  function evictSpaceCache(spaceId) {
    if (typeof spaceId === 'string') {
      for (const key of Array.from(inFlightSync.keys())) {
        if (key.startsWith(spaceId + '\0')) inFlightSync.delete(key)
      }
      if (catalogCache.delete(spaceId)) {
        cacheMetrics.evictions += 1
      }
    }
  }

  function touchSpaceCache(spaceId, record) {
    catalogCache.delete(spaceId)
    catalogCache.set(spaceId, record)
    while (catalogCache.size > maxCatalogSpaces) {
      const oldest = catalogCache.keys().next().value
      catalogCache.delete(oldest)
      cacheMetrics.evictions += 1
    }
  }

  function resolveSpace(spaceId) {
    if (!registry && !Array.isArray(router?.spaces)) throw Object.assign(new Error(routerError), { status: 503 })
    if (typeof spaceId !== 'string' || !spaceId) throw new Error('请先在面板里选择一个记忆空间')
    if (!registry && !router.enabled()) throw new Error('分区记忆（reme-spaces）当前未启用')
    const space = registry ? registry.get(spaceId) : router.spaces.find((candidate) => candidate.id === spaceId)
    if (!space || space.id !== spaceId) {
      evictSpaceCache(spaceId)
      throw new Error('未知的记忆空间：' + spaceId)
    }
    if (space.revoked) {
      evictSpaceCache(spaceId)
      throw Object.assign(new Error('记忆空间授权已撤回：' + spaceId), { status: 403 })
    }
    if (space.fault) {
      evictSpaceCache(spaceId)
      throw Object.assign(new Error(space.fault), { status: 503 })
    }
    if (space.starting) {
      throw Object.assign(new Error('记忆空间正在启动：' + spaceId), { status: 503 })
    }
    if (typeof space.assertAvailable === 'function') {
      try {
        space.assertAvailable()
      } catch (error) {
        evictSpaceCache(spaceId)
        throw Object.assign(new Error(error?.message || String(error)), { status: 403 })
      }
    }
    if (!registry && router.resolveSpace(space.root) !== space) {
      evictSpaceCache(spaceId)
      throw new Error('记忆空间目录被重定向，拒绝读取：' + spaceId)
    }
    if (!isLoopbackEndpoint(space.endpoint)) {
      evictSpaceCache(spaceId)
      throw new Error('记忆空间端点不在本机白名单内：' + spaceId)
    }
    return space
  }

  function assertStillSameSpace(spaceId, space) {
    if (space.revoked) {
      evictSpaceCache(spaceId)
      return failure(spaceId + ' 授权已撤回，请重新读取', 403)
    }
    if (registry) {
      let current = null
      try {
        current = registry.get(spaceId)
      } catch {
        current = null
      }
      if (current !== space) {
        evictSpaceCache(spaceId)
        return failure(spaceId + ' 配置已更新，请重新读取', 409)
      }
    } else if (!router.enabled() || router.resolveSpace(space.root) !== space) {
      evictSpaceCache(spaceId)
      return failure(spaceId + ' 配置已更新，请重新读取', 409)
    }
    return null
  }

  async function call(spaceId, job, payload) {
    if (!allowedJobs.includes(job)) return failure('面板只允许只读操作', 403)
    let space
    try {
      space = resolveSpace(spaceId)
      if (registry) {
        const result = await space.client.request(job, payload, space, space.requestTimeoutMs || timeoutMs)
        const mismatch = assertStillSameSpace(spaceId, space)
        if (mismatch) return mismatch
        if (!result.ok) {
          if (result.status === 401 || result.status === 403 || result.status === 409) evictSpaceCache(spaceId)
          return failure(spaceId + '：' + result.error, result.status)
        }
        return result
      }
    } catch (error) {
      return failure((typeof spaceId === 'string' ? spaceId + '：' : '') + error.message, error?.status || 403)
    }
    let token = ''
    try {
      token = readFileSync(space.tokenFile, 'utf8').trim()
    } catch {
      evictSpaceCache(spaceId)
      return failure(spaceId + '：读不到该空间的服务凭据', 403)
    }
    if (!token) {
      evictSpaceCache(spaceId)
      return failure(spaceId + '：该空间的服务凭据为空', 403)
    }
    try {
      const response = await request(space.endpoint + '/' + job, {
        method: 'POST',
        redirect: 'error',
        headers: { 'Content-Type': 'application/json', 'X-ReMe-API-Token': token },
        body: JSON.stringify(payload),
        signal: AbortSignal.timeout(timeoutMs),
      })
      const body = await response.json().catch(() => ({}))
      const ok = response.ok && body.success !== false
      const mismatch = assertStillSameSpace(spaceId, space)
      if (mismatch) return mismatch
      if (!ok && (response.status === 401 || response.status === 403 || response.status === 409)) {
        evictSpaceCache(spaceId)
      }
      return {
        ok,
        status: response.status,
        answer: body.answer ?? '',
        metadata: body.metadata ?? {},
        error: ok ? '' : spaceId + '：' + String(body.answer || body.detail || 'HTTP ' + response.status).slice(0, 300),
      }
    } catch (error) {
      return failure(space.id + ' 服务无响应（' + space.endpoint + '）：' + (error?.message || error))
    }
  }

  /**
   * Build or incrementally refresh a space's lightweight catalog metadata.
   * Always authorizes via backend `list` FIRST (1 single RPC), never loops `load`.
   * Coalesces concurrent in-flight scans for the same `(spaceId, fingerprint)`.
   */
  async function syncSpaceCatalog(spaceId) {
    let space
    try {
      space = resolveSpace(spaceId)
    } catch (error) {
      return { ok: false, response: failure((typeof spaceId === 'string' ? spaceId + '：' : '') + error.message, error?.status || 403) }
    }

    const fingerprint = computeSpaceFingerprint(space, options)
    const flightKey = spaceId + '\0' + fingerprint
    if (inFlightSync.has(flightKey)) {
      cacheMetrics.coalescedHits += 1
      const shared = await inFlightSync.get(flightKey)
      const mismatchAfterJoin = assertStillSameSpace(spaceId, space)
      if (mismatchAfterJoin) return { ok: false, response: mismatchAfterJoin }
      return shared
    }

    const run = (async () => {
      let existing = catalogCache.get(spaceId)
      if (existing && existing.fingerprint !== fingerprint) {
        evictSpaceCache(spaceId)
        existing = undefined
      }

      // 1. Always authorize and obtain the live permitted file list via 1 backend `list` RPC.
      const listResult = await call(spaceId, 'list', {
        path: '',
        recursive: true,
        sort_by: 'mtime',
        extensions: ['md', 'markdown', 'txt', 'yaml', 'yml'],
        limit: LIST_LIMIT,
      })
      if (!listResult.ok) {
        if (listResult.status === 401 || listResult.status === 403 || listResult.status === 404 || listResult.status === 409) {
          evictSpaceCache(spaceId)
        }
        return { ok: false, response: listResult }
      }

      const mismatchAfterList = assertStillSameSpace(spaceId, space)
      if (mismatchAfterList) return { ok: false, response: mismatchAfterList }

      const rawAuthorizedFiles = filterAuthorizedFiles(listResult.metadata?.items, space)
      const realRoot = resolveVerifiedLocalMemoryRoot(space, rawAuthorizedFiles, options)
      const guardReservedDirs = Boolean(space?.legacy) || isDirectDataDirRoot(space, realRoot)
      const files = guardReservedDirs
        ? rawAuthorizedFiles.filter((relPath) => !LEGACY_RESERVED_PATTERN.test(relPath))
        : rawAuthorizedFiles
      const limited = rawAuthorizedFiles.length >= LIST_LIMIT

      const prevEntries = existing?.entries || new Map()
      const prevStatKeys = existing?.statKeys || new Map()
      const nextEntries = new Map()
      const nextStatKeys = new Map()
      const upsertedPaths = new Set()
      const removedPaths = new Set()

      let metaComplete = false

      if (realRoot) {
        metaComplete = true
        const verifiedDirs = new Set([realRoot])
        let cursor = 0
        const worker = async () => {
          for (;;) {
            const idx = cursor
            cursor += 1
            if (idx >= files.length) return
            const relPath = files[idx]
            const fullPath = join(realRoot, relPath)
            try {
              const relCheck = relative(realRoot, resolve(fullPath))
              if (!relCheck || relCheck.startsWith('..') || relCheck.includes('..' + sep)) continue
              await verifyParentDirs(realRoot, relPath, verifiedDirs)
              const st = await lstat(fullPath)
              if (st.isSymbolicLink() || !st.isFile() || st.nlink !== 1) continue
              const statKey = makeStatKey(st)
              const prevMeta = prevEntries.get(relPath)
              if (prevMeta && prevStatKeys.get(relPath) === statKey) {
                cacheMetrics.statHits += 1
                nextEntries.set(relPath, prevMeta)
                nextStatKeys.set(relPath, statKey)
                continue
              }
              const text = await readBoundedUtf8(fullPath, st, maxCatalogFileBytes)
              cacheMetrics.diskReads += 1
              const meta = extractNoteMetadata(relPath, text, { mtimeMs: st.mtimeMs, size: st.size })
              nextEntries.set(relPath, meta)
              nextStatKeys.set(relPath, statKey)
              upsertedPaths.add(relPath)
            } catch {
              // Skip vanished, redirected, or unreadable files without aborting the catalog.
            }
          }
        }
        const workers = []
        const count = Math.min(CATALOG_SCAN_CONCURRENCY, Math.max(1, files.length))
        for (let i = 0; i < count; i += 1) workers.push(worker())
        await Promise.all(workers)
      } else if (Array.isArray(listResult.metadata?.entries)) {
        // Optional backend-supplied metadata entries (still zero per-note RPCs).
        metaComplete = true
        const byPath = new Map()
        for (const raw of listResult.metadata.entries) {
          if (raw && typeof raw === 'object' && typeof raw.path === 'string') byPath.set(raw.path, raw)
        }
        for (const relPath of files) {
          const raw = byPath.get(relPath)
          const statKey = raw ? `${raw.mtimeMs || 0}:${raw.size || 0}:${raw.lineCount || 0}` : 'stub'
          if (prevEntries.has(relPath) && prevStatKeys.get(relPath) === statKey) {
            cacheMetrics.statHits += 1
            nextEntries.set(relPath, prevEntries.get(relPath))
            nextStatKeys.set(relPath, statKey)
          } else {
            const meta = raw
              ? {
                  ...makeStubMetadata(relPath, raw),
                  partial: Boolean(raw.partial),
                }
              : makeStubMetadata(relPath)
            nextEntries.set(relPath, meta)
            nextStatKeys.set(relPath, statKey)
            upsertedPaths.add(relPath)
          }
        }
      } else {
        // No local directory accessible and backend only returned paths: return lightweight stubs
        // without ever firing per-note `load` RPCs.
        metaComplete = false
        for (const relPath of files) {
          const statKey = 'path-only'
          if (prevEntries.has(relPath) && prevStatKeys.get(relPath) === statKey) {
            cacheMetrics.statHits += 1
            nextEntries.set(relPath, prevEntries.get(relPath))
            nextStatKeys.set(relPath, statKey)
          } else {
            nextEntries.set(relPath, makeStubMetadata(relPath))
            nextStatKeys.set(relPath, statKey)
            upsertedPaths.add(relPath)
          }
        }
      }

      // Re-verify space validity after async disk scan before storing or returning anything.
      const mismatchAfterScan = assertStillSameSpace(spaceId, space)
      if (mismatchAfterScan) return { ok: false, response: mismatchAfterScan }

      // Keep only files that survived authorization + local safety checks.
      const activeFiles = files.filter((path) => nextEntries.has(path))
      const activeSet = new Set(activeFiles)
      for (const oldPath of prevEntries.keys()) {
        if (!activeSet.has(oldPath)) removedPaths.add(oldPath)
      }

      const versionHash = computeCatalogVersion(fingerprint, activeFiles, nextStatKeys)
      const prevVersion = existing?.version || ''
      const unchanged = Boolean(existing && prevVersion === versionHash && existing.metaComplete === metaComplete)

      const history = existing?.history ? existing.history.slice() : []
      if (existing && !unchanged && prevVersion) {
        history.push({
          fromVersion: prevVersion,
          toVersion: versionHash,
          upserted: new Set(upsertedPaths),
          removed: new Set(removedPaths),
        })
        while (history.length > MAX_DELTA_HISTORY) history.shift()
      }

      const overview = unchanged && existing.overview ? existing.overview : buildOverview(activeFiles, nextEntries)
      const record = {
        spaceId,
        fingerprint,
        version: versionHash,
        files: activeFiles,
        limited,
        metaComplete,
        entries: nextEntries,
        statKeys: nextStatKeys,
        overview,
        history,
        updatedAt: Date.now(),
      }
      touchSpaceCache(spaceId, record)
      return { ok: true, record }
    })()

    inFlightSync.set(flightKey, run)
    try {
      return await run
    } finally {
      if (inFlightSync.get(flightKey) === run) inFlightSync.delete(flightKey)
    }
  }

  function computeDeltaSince(record, sinceVersion) {
    if (!sinceVersion || sinceVersion === record.version) return null
    const startIdx = record.history.findIndex((step) => step.fromVersion === sinceVersion)
    if (startIdx === -1) return null
    const netUpserted = new Set()
    const netRemoved = new Set()
    for (let i = startIdx; i < record.history.length; i += 1) {
      const step = record.history[i]
      for (const path of step.upserted) {
        netRemoved.delete(path)
        netUpserted.add(path)
      }
      for (const path of step.removed) {
        netUpserted.delete(path)
        netRemoved.add(path)
      }
    }
    const upserted = []
    for (const path of netUpserted) {
      const item = record.entries.get(path)
      if (item) upserted.push(item)
    }
    const removed = Array.from(netRemoved)
    if (upserted.length + removed.length > Math.max(200, Math.floor(record.files.length * 0.4))) {
      return null
    }
    return { upserted, removed }
  }

  return {
    spaces() {
      try {
        if (!registry && !Array.isArray(router?.spaces)) throw new Error(routerError)
        const spaces = registry ? registry.panelSpaces?.() ?? registry.list() : router.spaces
        const liveIds = new Set(spaces.map((space) => space.id))
        for (const cachedId of Array.from(catalogCache.keys())) {
          if (!liveIds.has(cachedId)) evictSpaceCache(cachedId)
        }
        return {
          ok: true,
          enabled: Boolean(registry || router.enabled()),
          spaces: spaces.map((space) => ({
            id: space.id,
            label: space.name || space.label || space.id,
            root: space.workspaceDirs?.join(' · ') || space.root || '',
            endpoint: !registry && isLoopbackEndpoint(space.endpoint) ? space.endpoint : '',
            fingerprint: computeSpaceFingerprint(space, options),
          })),
        }
      } catch (error) {
        return { ok: false, enabled: false, spaces: [], error: error.message }
      }
    },
    async list(input) {
      const result = await call(input?.space, 'list', {
        path: '',
        recursive: true,
        sort_by: 'mtime',
        extensions: ['md', 'markdown', 'txt', 'yaml', 'yml'],
        limit: LIST_LIMIT,
      })
      let space = null
      if (result.ok) {
        try {
          space = resolveSpace(input?.space)
        } catch {
          space = null
        }
      }
      const rawItems = Array.isArray(result.metadata?.items) ? result.metadata.items : []
      const items = result.ok ? filterAuthorizedFiles(rawItems, space) : []
      return { ...result, metadata: {}, files: items, limited: rawItems.length >= LIST_LIMIT }
    },
    async overview(input) {
      cacheMetrics.overviewCalls += 1
      const synced = await syncSpaceCatalog(input?.space)
      if (!synced.ok) return synced.response
      const { record } = synced
      const ifVersion = typeof input?.ifVersion === 'string' ? input.ifVersion : ''
      if (ifVersion && ifVersion === record.version) {
        cacheMetrics.unchangedHits += 1
        return {
          ok: true,
          status: 200,
          unchanged: true,
          version: record.version,
          spaceFingerprint: record.fingerprint,
          totalFiles: record.files.length,
          limited: record.limited,
          metaComplete: record.metaComplete,
          error: '',
        }
      }
      return {
        ok: true,
        status: 200,
        unchanged: false,
        version: record.version,
        spaceFingerprint: record.fingerprint,
        totalFiles: record.files.length,
        limited: record.limited,
        metaComplete: record.metaComplete,
        overview: record.overview,
        error: '',
      }
    },
    async catalog(input) {
      cacheMetrics.catalogCalls += 1
      const synced = await syncSpaceCatalog(input?.space)
      if (!synced.ok) return synced.response
      const { record } = synced

      const includeOverview = input?.includeOverview !== false
      const hasSliceParams =
        Number.isFinite(input?.offset) ||
        Number.isFinite(input?.limit) ||
        Boolean(input?.query || input?.bucket || input?.tag || input?.sort)

      if (hasSliceParams) {
        const matched = filterAndSortItems(record.files, record.entries, input)
        const offset = Number.isFinite(input?.offset) ? Math.max(0, Math.floor(input.offset)) : 0
        const limit = Number.isFinite(input?.limit)
          ? Math.max(1, Math.min(LIST_LIMIT, Math.floor(input.limit)))
          : matched.length
        const items = matched.slice(offset, offset + limit)
        return {
          ok: true,
          status: 200,
          mode: 'slice',
          unchanged: false,
          version: record.version,
          spaceFingerprint: record.fingerprint,
          totalFiles: record.files.length,
          totalMatched: matched.length,
          offset,
          limit,
          limited: record.limited,
          metaComplete: record.metaComplete,
          items,
          ...(includeOverview ? { overview: record.overview } : {}),
          error: '',
        }
      }

      const ifVersion = typeof input?.ifVersion === 'string' ? input.ifVersion : ''
      if (ifVersion && ifVersion === record.version) {
        cacheMetrics.unchangedHits += 1
        return {
          ok: true,
          status: 200,
          mode: 'unchanged',
          unchanged: true,
          version: record.version,
          spaceFingerprint: record.fingerprint,
          totalFiles: record.files.length,
          limited: record.limited,
          metaComplete: record.metaComplete,
          error: '',
        }
      }

      const sinceVersion = typeof input?.sinceVersion === 'string' ? input.sinceVersion : ifVersion
      if (sinceVersion) {
        const delta = computeDeltaSince(record, sinceVersion)
        if (delta) {
          cacheMetrics.deltaHits += 1
          return {
            ok: true,
            status: 200,
            mode: 'delta',
            unchanged: false,
            version: record.version,
            baseVersion: sinceVersion,
            spaceFingerprint: record.fingerprint,
            files: record.files,
            limited: record.limited,
            metaComplete: record.metaComplete,
            upserted: delta.upserted,
            removed: delta.removed,
            ...(includeOverview ? { overview: record.overview } : {}),
            error: '',
          }
        }
      }

      cacheMetrics.fullResponses += 1
      const items = record.files.map((path) => record.entries.get(path))
      return {
        ok: true,
        status: 200,
        mode: 'full',
        unchanged: false,
        version: record.version,
        spaceFingerprint: record.fingerprint,
        files: record.files,
        limited: record.limited,
        metaComplete: record.metaComplete,
        items,
        ...(includeOverview ? { overview: record.overview } : {}),
        error: '',
      }
    },
    async load(input) {
      if (!isRelativeTextPath(input?.path)) return failure('需要工作区内的相对文本路径', 400)
      let space
      try {
        space = resolveSpace(input?.space)
      } catch (error) {
        return failure((typeof input?.space === 'string' ? input.space + '：' : '') + error.message, error?.status || 403)
      }
      if (isInternalPrivatePath(input.path)) {
        return failure(space.id + '：禁止读取内部私有目录或临时文件', 403)
      }
      if (space.legacy && LEGACY_RESERVED_PATTERN.test(input.path)) {
        return failure(space.id + '：禁止读取保留目录', 403)
      }
      const result = await call(input?.space, 'load', { path: input.path })
      if (!result.ok && result.status === 404) {
        const cached = catalogCache.get(input?.space)
        if (cached && cached.entries.has(input.path)) {
          cached.entries.delete(input.path)
          cached.statKeys.delete(input.path)
          cached.files = cached.files.filter((p) => p !== input.path)
        }
      }
      return {
        ...result,
        content: result.ok ? String(result.answer ?? '') : undefined,
        path: typeof result.metadata?.path === 'string' ? result.metadata.path : input.path,
        mtime: typeof result.metadata?.mtime === 'string' ? result.metadata.mtime : undefined,
        size: typeof result.metadata?.size === 'number' ? result.metadata.size : undefined,
      }
    },
    async search(input) {
      const query = typeof input?.query === 'string' ? input.query.trim().slice(0, 1000) : ''
      if (!query) return failure('检索词为空', 400)
      const limit = Number.isFinite(input?.limit) ? Math.max(1, Math.min(50, Math.floor(input.limit))) : 30
      const minScore = Number.isFinite(input?.minScore) ? Math.max(0, input.minScore) : undefined
      const result = await call(input?.space, 'search', { query, limit, min_score: minScore })
      if (result.ok && Array.isArray(result.metadata?.results)) {
        const filtered = result.metadata.results.filter(
          (row) => !row || typeof row.path !== 'string' || !isInternalPrivatePath(row.path)
        )
        if (filtered.length !== result.metadata.results.length) {
          return {
            ...result,
            metadata: {
              ...result.metadata,
              results: filtered,
            },
          }
        }
      }
      return result
    },
    async diagnostics(input) {
      const [health, status] = await Promise.all([
        call(input?.space, 'health_check', {}),
        call(input?.space, 'status', {}),
      ])
      return { ok: health.ok && status.ok, health, status, error: health.error || status.error || '' }
    },
    async hot(input) {
      const id = input?.space
      try {
        const space = resolveSpace(id)
        if (space.hotEnabled === false) return failure(id + '：热层未启用', 403)
        if (registry) {
          await space.check()
          space.checkHot?.()
          if (registry.get(id) !== space || space.revoked) {
            evictSpaceCache(id)
            return failure(id + ' 配置已更新，请重新读取', 409)
          }
        } else {
          const health = await call(id, 'health_check', {})
          if (!health.ok) return health
        }
        return readHotLayer(registry ? space.hotDir : space.hotDir || options.hotDir)
      } catch (error) {
        return failure((typeof id === 'string' ? id + '：' : '') + '读取热层失败：' + error.message, error.status || 503)
      }
    },
    // Exposed strictly for test verification; NOT registered as RPC methods.
    _call: call,
    _cacheStats: () => ({ ...cacheMetrics, cachedSpaces: catalogCache.size }),
    _evictSpace: evictSpaceCache,
  }
}

function buildRuntimeLogic(config, ctx, deps) {
  const resolved = resolvePluginConfig(config, deps.env ?? process.env, ctx, { homedir: deps.homeDir })
  let router = null
  let routerError = MISSING_ROUTER_MSG

  if (resolved.routerFile) {
    try {
      router = createRequire(import.meta.url)(resolved.routerFile)
      routerError = ''
    } catch (error) {
      router = null
      routerError = '无法加载分区路由文件（' + resolved.routerFile + '）：' + (error?.message || error)
    }
  }

  return {
    resolved,
    router,
    routerError,
    logic: createGatewayLogic(router, fetch, { hotDir: resolved.hotDir, routerError }),
  }
}

export async function apply(ctx, config = {}, deps = {}) {
  // Never discover or evaluate an unrelated legacy router in unified mode.
  let state = deps.registry ? { logic: createGatewayLogic(deps.registry) } : buildRuntimeLogic(config, ctx, deps)
  const { TypertRemoteService, Remote } = await hostModule('dsh-typert-protocol')
  const initializers = []

  class RemePanelGateway extends TypertRemoteService {
    constructor(context) {
      super(context, 'remePanel')
      for (const initialize of initializers) initialize.call(this)
    }
    spaces() {
      return state.logic.spaces()
    }
    list(input) {
      return state.logic.list(input)
    }
    catalog(input) {
      return state.logic.catalog(input)
    }
    overview(input) {
      return state.logic.overview(input)
    }
    load(input) {
      return state.logic.load(input)
    }
    search(input) {
      return state.logic.search(input)
    }
    diagnostics(input) {
      return state.logic.diagnostics(input)
    }
    hot(input) {
      return state.logic.hot(input)
    }
  }

  // Equivalent of decorating each method with @Remote("<name>").
  for (const method of REMOTE_METHODS) {
    Remote(method)(RemePanelGateway.prototype[method], {
      kind: 'method',
      name: method,
      static: false,
      private: false,
      addInitializer: (initialize) => initializers.push(initialize),
    })
  }

  await ctx.plugin(RemePanelGateway)
  if (typeof deps?.onPanelGatewayReady === 'function') {
    deps.onPanelGatewayReady({
      invalidateSpace: (spaceId) => state.logic._evictSpace?.(spaceId),
      getLogic: () => state.logic,
    })
  }
  if (deps.registry) return
  ctx.on?.('loader/volatile-update', () => {
    state = buildRuntimeLogic(config, ctx, deps)
    ctx.logger?.info?.(
      'dsh-memory-panel ' +
        version +
        ' reconfigured (router=' +
        state.resolved.sources.routerFile +
        ', hot=' +
        state.resolved.sources.hotDir +
        ')'
    )
  })

  if (state.router && Array.isArray(state.router.spaces)) {
    ctx.logger?.info?.(
      'dsh-memory-panel ' +
        version +
        ' active (merged read-only remePanel gateway; router=' +
        state.resolved.sources.routerFile +
        ', hot=' +
        state.resolved.sources.hotDir +
        '): ' +
        state.router.spaces.map((space) => space.id).join(',')
    )
  } else {
    ctx.logger?.warn?.('dsh-memory-panel ' + version + ' active (unconfigured/read-only): ' + state.routerError)
  }
}
