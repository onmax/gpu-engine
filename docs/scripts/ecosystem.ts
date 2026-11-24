// `pnpm ecosystem [path]`: writes docs/ecosystem.json from projects.json of the private list repository
// onmax/awesome-tiny-webgpu-models, through `gh api`, or from a local copy at `path`. It drops every entry whose record
// names a word that `pnpm leak` bans, read from the same pattern (scripts/leak-pattern.ts), checks the shape the
// Ecosystem page reads, and writes the rest. Without a valid pattern it exits 2 and writes nothing. Never edit
// docs/ecosystem.json by hand (AGENTS.md).
import { execFileSync } from 'node:child_process'
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { loadLeakPattern } from '../../scripts/leak-pattern.ts'
import { sniff, svgText } from './icons.ts'

export const listRepo = 'onmax/awesome-tiny-webgpu-models'

export const kinds = ['model', 'toolkit', 'integration'] as const
export const categories = ['code', 'language', 'search', 'vision', 'design', 'toolkit'] as const
export const backends = ['webgpu', 'cpu', 'wasm', 'webgl'] as const

export interface ProjectStats {
  stars: number | null
  createdAt: string | null
  pushedAt: string | null
  archived: boolean
  license: string | null
  npmWeeklyDownloads: number | null
}

export interface Project {
  name: string
  repo: string
  kind: (typeof kinds)[number]
  category: (typeof categories)[number]
  description: string
  homepage: string | null
  npm: string | null
  params: number | null
  weightsBytes: number | null
  precision: string | null
  backends: (typeof backends)[number][]
  training: string | null
  integrates: string | null
  sources: Record<string, string>
  added: string
  /** `icons/<owner>--<repo>.<ext>` in the list repository; the sync copies it to `public/ecosystem/`. */
  icon: string | null
  stats: ProjectStats
}

export interface Ecosystem {
  refreshedAt: string
  projects: Project[]
}

const repoPattern = /^[A-Za-z0-9-]+\/[A-Za-z0-9._-]+$/
const recordKeys = [
  'name',
  'repo',
  'kind',
  'category',
  'description',
  'homepage',
  'npm',
  'params',
  'weightsBytes',
  'precision',
  'backends',
  'training',
  'integrates',
  'sources',
  'added',
  'icon',
  'stats',
]

const renderedFields = ['name', 'repo', 'description', 'homepage', 'npm', 'precision', 'integrates']

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)
const isString = (value: unknown): value is string => typeof value === 'string' && value !== ''
const orNull =
  <T>(check: (value: unknown) => value is T) =>
  (value: unknown): value is T | null =>
    value === null || check(value)
const isCount = (value: unknown): value is number => typeof value === 'number' && Number.isInteger(value) && value >= 0
const isoDateTime = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})$/
/** An ISO 8601 date-time that names a real calendar date and time: `2026-02-30T08:00:00Z` fails. */
const isDate = (value: unknown): value is string => {
  if (typeof value !== 'string' || !isoDateTime.test(value) || Number.isNaN(Date.parse(value))) return false
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?/.exec(value)
  if (!match) return false
  const part = (index: number) => Number(match[index] ?? 0)
  const [year, month, day, hour, minute, second] = [part(1), part(2), part(3), part(4), part(5), part(6)]
  const date = new Date(Date.UTC(year, month - 1, day))
  return (
    date.getUTCFullYear() === year &&
    date.getUTCMonth() === month - 1 &&
    date.getUTCDate() === day &&
    hour < 24 &&
    minute < 60 &&
    second < 60
  )
}
const isHttps = (value: unknown): value is string => typeof value === 'string' && /^https:\/\/[^\s]+$/.test(value)
const namesGithub = (value: unknown) => typeof value === 'string' && /github\.com/i.test(value)
/** An absolute https URL, written with `https://`, off github.com and safe as a Markdown link destination. */
/** A homepage as written in projects.json: `https://`, an absolute URL, no Markdown or HTML delimiters. */
const isHomepageInput = (value: unknown): value is string =>
  typeof value === 'string' && value.startsWith('https://') && !/[\s()<>\\]/.test(value) && URL.canParse(value)
/**
 * A homepage as the snapshot stores it: already the parsed `href` the page links, so the banned-name checks of the
 * sync and of `pnpm leak` see the published URL. Parsing can decode `%29` to `)` or `%6F` to `o`.
 */
const isHomepage = (value: unknown): value is string => {
  if (!isHomepageInput(value)) return false
  const url = new URL(value)
  const host = url.hostname.replace(/\.$/, '')
  return url.href === value && url.protocol === 'https:' && host !== 'github.com' && !host.endsWith('.github.com')
}
// npm's rule for new package names: lowercase, URL-safe, at most 214 characters, an optional @scope/.
const npmName = /^(?:@[a-z0-9-~][a-z0-9-._~]*\/)?[a-z0-9-~][a-z0-9-._~]*$/
const isNpmName = (value: unknown): value is string =>
  typeof value === 'string' && value.length <= 214 && npmName.test(value)
const iconExts = ['png', 'ico', 'jpg', 'webp', 'gif', 'svg'] as const
/** The icon path of a repo: `icons/<owner>--<repo>.<ext>`, the only form the sync copies and the page links. */
export const isIconPath = (value: unknown, repo: string): value is string =>
  typeof value === 'string' && iconExts.some((ext) => value === `icons/${repo.replace('/', '--')}.${ext}`)
const isOneOf =
  <T extends string>(values: readonly T[]) =>
  (value: unknown): value is T =>
    values.some((allowed) => allowed === value)

/** The problems of one entry of projects.json, as `field: problem` lines. An empty list means the entry is valid. */
export function entryProblems(entry: unknown): string[] {
  if (!isObject(entry)) return ['the entry is not an object']
  const problems: string[] = []
  const keys = Object.keys(entry)
  const missing = recordKeys.filter((key) => !keys.includes(key))
  const extra = keys.filter((key) => !recordKeys.includes(key))
  if (missing.length > 0) problems.push(`missing keys: ${missing.join(', ')}`)
  if (extra.length > 0) problems.push(`unknown keys: ${extra.join(', ')}`)
  const check = (field: string, ok: boolean, expected: string) => {
    if (keys.includes(field) && !ok)
      problems.push(`${field}: expected ${expected}, got ${JSON.stringify(entry[field])}`)
  }
  check('name', isString(entry.name), 'a non-empty string')
  check('repo', typeof entry.repo === 'string' && repoPattern.test(entry.repo), 'owner/name')
  check('kind', isOneOf(kinds)(entry.kind), kinds.join(' | '))
  check('category', isOneOf(categories)(entry.category), categories.join(' | '))
  check('description', isString(entry.description), 'a non-empty string')
  check(
    'homepage',
    orNull(isHomepage)(entry.homepage),
    'an https URL off github.com, without whitespace, parentheses, angle brackets or backslashes, or null',
  )
  check('npm', orNull(isNpmName)(entry.npm), 'an npm package name or null')
  check('params', entry.params === null || (isCount(entry.params) && entry.params > 0), 'a positive integer or null')
  check(
    'weightsBytes',
    entry.weightsBytes === null || (isCount(entry.weightsBytes) && entry.weightsBytes > 0),
    'a positive integer or null',
  )
  check('precision', orNull(isString)(entry.precision), 'a string or null')
  check(
    'backends',
    Array.isArray(entry.backends) &&
      entry.backends.length > 0 &&
      entry.backends.every(isOneOf(backends)) &&
      new Set(entry.backends).size === entry.backends.length,
    `a non-empty list of distinct ${backends.join(' | ')}`,
  )
  check('training', orNull(isString)(entry.training), 'a string or null')
  check(
    'integrates',
    entry.kind === 'integration'
      ? typeof entry.integrates === 'string' && repoPattern.test(entry.integrates)
      : entry.integrates === null,
    entry.kind === 'integration' ? 'owner/name' : 'null',
  )
  check('sources', isObject(entry.sources) && Object.values(entry.sources).every(isHttps), 'an object of https URLs')
  check('added', typeof entry.added === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(entry.added), 'YYYY-MM-DD')
  check(
    'icon',
    entry.icon === null || (typeof entry.repo === 'string' && isIconPath(entry.icon, entry.repo)),
    'icons/<owner>--<repo>.<png | ico | jpg | webp | gif | svg> for the entry repo, or null',
  )
  const stats = entry.stats
  check(
    'stats',
    isObject(stats) &&
      orNull(isCount)(stats.stars) &&
      orNull(isDate)(stats.createdAt) &&
      orNull(isDate)(stats.pushedAt) &&
      typeof stats.archived === 'boolean' &&
      orNull(isString)(stats.license) &&
      orNull(isCount)(stats.npmWeeklyDownloads),
    '{ stars, createdAt, pushedAt, archived, license, npmWeeklyDownloads }',
  )
  // The page prints these fields; none may name github.com, so the site shows no github.com text or link.
  for (const field of renderedFields)
    if (namesGithub(entry[field]) && !problems.some((problem) => problem.startsWith(`${field}: `)))
      problems.push(`${field}: names github.com, which the site never shows`)
  return problems
}

/** Checks the outer shape, `{ refreshedAt, projects: [...] }`, without looking inside the entries. */
export function parseShape(data: unknown): { refreshedAt: string; projects: unknown[] } {
  if (!isObject(data) || !isDate(data.refreshedAt) || !Array.isArray(data.projects))
    throw new Error('projects.json: expected { refreshedAt: <ISO 8601 date-time>, projects: [...] }')
  return { refreshedAt: data.refreshedAt, projects: data.projects }
}

const isProject = (entry: unknown): entry is Project => entryProblems(entry).length === 0

/** Checks the whole file and returns it typed, or throws with every problem it found. */
export function parseEcosystem(value: unknown): Ecosystem {
  const data = parseShape(value)
  const problems = data.projects.flatMap((entry, index) =>
    entryProblems(entry).map(
      (problem) => `projects[${index}]${isObject(entry) ? ` (${String(entry.repo)})` : ''}: ${problem}`,
    ),
  )
  const repos = data.projects.map((entry) => (isObject(entry) ? entry.repo : undefined))
  for (const [index, repo] of repos.entries())
    if (repos.indexOf(repo) !== index) problems.push(`projects[${index}]: repo ${String(repo)} is listed twice`)
  if (problems.length > 0) throw new Error(`projects.json has ${problems.length} problem(s):\n${problems.join('\n')}`)
  return { refreshedAt: data.refreshedAt, projects: data.projects.filter(isProject) }
}

/**
 * Whether `banned`, the `pnpm leak` pattern without its docs-code exception, matches the record as one string or any
 * line the record takes in docs/ecosystem.json, the lines `pnpm leak` reads.
 */
function namesBanned(project: unknown, banned: RegExp): boolean {
  // Nested as in the file, so each line has the indentation and array layout it gets there; drop the wrapper lines.
  const lines = format(JSON.stringify({ projects: [project] }, null, 2))
    .split('\n')
    .slice(2, -2)
  return banned.test(JSON.stringify(project) ?? '') || lines.some((line) => banned.test(line))
}

/** The entry with a valid homepage input replaced by its parsed `href`, the URL the page publishes. */
function canonicalHomepage(entry: unknown): unknown {
  if (!isObject(entry) || !isHomepageInput(entry.homepage)) return entry
  return { ...entry, homepage: new URL(entry.homepage).href }
}

/**
 * Reads projects.json (a parsed value), checks its outer shape, drops the banned entries, checks the rest and returns
 * the file to write with the indexes of the dropped entries in `projects`. Throws, before anything is written, when
 * the outer shape or a kept entry is wrong.
 */
export function sync(data: unknown, banned: RegExp): { ecosystem: Ecosystem; dropped: number[] } {
  const { refreshedAt, projects } = parseShape(data)
  const kept: unknown[] = []
  const dropped: number[] = []
  for (const [index, source] of projects.entries()) {
    if (namesBanned(source, banned)) {
      dropped.push(index)
      continue
    }
    const canonical = canonicalHomepage(source)
    if (canonical !== source && namesBanned(canonical, banned)) dropped.push(index)
    else kept.push(canonical)
  }
  const ecosystem = parseEcosystem({ refreshedAt, projects: kept })
  checkSnapshot(ecosystem, banned)
  return { ecosystem, dropped }
}

function checkSnapshot(ecosystem: Ecosystem, banned: RegExp): void {
  const matched = serialize(ecosystem)
    .split('\n')
    .filter((line) => banned.test(line)).length
  if (matched > 0)
    throw new Error(`${matched} line(s) of the file outside any dropped record match the banned-name pattern`)
}

/** Where the page finds an icon: `public/ecosystem/<owner>--<repo>.<ext>`, served at `/ecosystem/<file>`. */
export const iconFile = (icon: string) => icon.slice('icons/'.length)

/**
 * The icon files to publish, read through `read` (null when the file is missing). An icon that is missing, is not an
 * image the site serves (sniff in icons.ts) or is an SVG whose text matches the banned-name pattern is left out, and
 * its entry's icon becomes null, so the page never links a file the sync did not write.
 */
export function syncIcons(
  ecosystem: Ecosystem,
  read: (icon: string) => Uint8Array | null,
  banned: RegExp,
): { ecosystem: Ecosystem; files: Map<string, Uint8Array>; rejected: number } {
  const files = new Map<string, Uint8Array>()
  let rejected = 0
  const projects = ecosystem.projects.map((project) => {
    if (project.icon === null) return project
    const bytes = read(project.icon)
    const ext = bytes === null ? null : sniff(bytes)
    const text = bytes === null ? null : svgText(bytes)
    if (
      bytes === null ||
      ext === null ||
      !project.icon.endsWith(`.${ext}`) ||
      (text !== null && (banned.test(text) || text.split('\n').some((line) => banned.test(line))))
    ) {
      rejected++
      return { ...project, icon: null }
    }
    files.set(iconFile(project.icon), bytes)
    return project
  })
  const snapshot = { ...ecosystem, projects }
  checkSnapshot(snapshot, banned)
  return { ecosystem: snapshot, files, rejected }
}

/** The log line for the dropped entries. It names only their count and indexes, so it never prints a banned word. */
export function droppedMessage(dropped: number[]): string {
  const where = dropped.map((index) => `projects[${index}]`).join(', ')
  return `ecosystem: dropped ${dropped.length} ${dropped.length === 1 ? 'entry' : 'entries'} (${where}) whose record names a word pnpm leak bans`
}

// `vp fmt` (printWidth 120) prints an array of plain values on one line when it fits there.
const printWidth = 120
const valueArray = /^( *)("[^"\n]*": )?\[\n((?: *(?:"(?:[^"\\\n]|\\.)*"|-?[\d.eE+-]+|true|false|null),?\n)+) *\](,?)$/gm

/** The file as `vp fmt` leaves it, so a sync of unchanged data changes nothing and `vp check` passes. */
export function serialize(ecosystem: Ecosystem): string {
  return `${format(JSON.stringify(ecosystem, null, 2))}\n`
}

/** JSON from `JSON.stringify(value, null, 2)` with short value arrays on one line, as `vp fmt` prints them. */
function format(json: string): string {
  return json.replace(valueArray, (block, indent: string, key = '', items: string, comma: string) => {
    const values = items.split('\n').flatMap((line) => (line.trim() ? [line.trim().replace(/,$/, '')] : []))
    const line = `${indent}${key}[${values.join(', ')}]${comma}`
    return line.length <= printWidth ? line : block
  })
}

if (import.meta.main) {
  const pattern = loadLeakPattern()
  if (pattern.status !== 'ok') {
    console.error(
      `ecosystem: wrote nothing. ${
        pattern.status === 'missing'
          ? `No banned-name pattern: set GPU_ENGINE_LEAK_PATTERN or write ${pattern.file}, as for pnpm leak.`
          : `The banned-name pattern is invalid: ${pattern.reason}.`
      }`,
    )
    process.exit(2)
  }
  const path = process.argv[2]
  const text = path
    ? readFileSync(path, 'utf8')
    : execFileSync(
        'gh',
        ['api', `repos/${listRepo}/contents/projects.json`, '-H', 'Accept: application/vnd.github.raw'],
        { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
      )
  // Only a file the source does not have (ENOENT, HTTP 404) is a missing icon. Any other failure (permissions, network,
  // rate limit, auth) throws, so the sync writes nothing rather than deleting the icons it could not read.
  const readIcon = (icon: string): Uint8Array | null => {
    try {
      if (path) return new Uint8Array(readFileSync(join(dirname(path), icon)))
      return new Uint8Array(
        execFileSync('gh', ['api', `repos/${listRepo}/contents/${icon}`, '-H', 'Accept: application/vnd.github.raw'], {
          maxBuffer: 16 * 1024 * 1024,
          stdio: ['ignore', 'pipe', 'pipe'],
        }),
      )
    } catch (error) {
      const missing = path
        ? error instanceof Error && 'code' in error && error.code === 'ENOENT'
        : error instanceof Error && 'stderr' in error && String(error.stderr).includes('HTTP 404')
      if (missing) return null
      throw new Error(
        `could not read ${icon} from ${path ?? listRepo}: ${error instanceof Error ? error.message : String(error)}`,
      )
    }
  }
  let result: ReturnType<typeof syncIcons> & { dropped: number[] }
  try {
    const { ecosystem, dropped } = sync(JSON.parse(text), pattern.banned)
    result = { ...syncIcons(ecosystem, readIcon, pattern.banned), dropped }
  } catch (error) {
    console.error(`ecosystem: wrote nothing. ${error instanceof Error ? error.message : String(error)}`)
    process.exit(1)
  }
  const { ecosystem, files, rejected, dropped } = result
  if (dropped.length > 0) console.log(droppedMessage(dropped))
  const iconDir = fileURLToPath(new URL('../public/ecosystem/', import.meta.url))
  mkdirSync(iconDir, { recursive: true })
  for (const file of readdirSync(iconDir)) if (!files.has(file)) rmSync(join(iconDir, file))
  for (const [file, bytes] of files) writeFileSync(join(iconDir, file), bytes)
  writeFileSync(fileURLToPath(new URL('../ecosystem.json', import.meta.url)), serialize(ecosystem))
  console.log(
    `ecosystem: wrote ecosystem.json with ${ecosystem.projects.length} project(s) and ${files.size} icon(s) from ${path ?? listRepo}, refreshed ${ecosystem.refreshedAt}${rejected > 0 ? `; left out ${rejected} icon(s) that are missing, not a served image or match the banned-name pattern` : ''}`,
  )
}
