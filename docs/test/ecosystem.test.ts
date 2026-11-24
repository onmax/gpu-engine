import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { renderHtml } from '@comark/html'
import { expect, test } from 'vitest'
import { escapeText, renderEcosystem, runsOn } from '../scripts/ecosystem-page.ts'
import {
  droppedMessage,
  entryProblems,
  parseEcosystem,
  type Project,
  serialize,
  sync,
  syncIcons,
} from '../scripts/ecosystem.ts'
import { isSafeSvg } from '../scripts/icons.ts'

const site = fileURLToPath(new URL('../', import.meta.url))
const root = fileURLToPath(new URL('../../', import.meta.url))
const fixture = JSON.parse(readFileSync(`${site}test/fixtures/projects.json`, 'utf8')) as {
  refreshedAt: string
  projects: Project[]
}
// The real pattern lives outside the repository (scripts/leak-pattern.ts), so these tests ban a made-up word.
const banned = /blorpton/i
const bannedEntries = fixture.projects.filter((project) => banned.test(JSON.stringify(project)))
const synced = sync(fixture, banned)
const page = renderEcosystem(synced.ecosystem)

test('the fixture holds a banned entry, an integration and an entry with no homepage and no npm', () => {
  expect(bannedEntries).toHaveLength(1)
  expect(fixture.projects.some((project) => project.kind === 'integration')).toBe(true)
  expect(fixture.projects.some((project) => project.homepage === null && project.npm === null)).toBe(true)
})

test('the sync drops the banned entry, keeps the rest in order and reports its index', () => {
  expect(synced.dropped).toEqual(bannedEntries.map((project) => fixture.projects.indexOf(project)))
  expect(synced.ecosystem.projects).toEqual(fixture.projects.filter((project) => !bannedEntries.includes(project)))
  expect(synced.ecosystem.refreshedAt).toBe(fixture.refreshedAt)
})

test('the fixture round-trips through the shape check and the written file', () => {
  const written = serialize(synced.ecosystem)
  expect(written.endsWith('}\n')).toBe(true)
  expect(written).toContain('\n  "projects": [\n')
  expect(parseEcosystem(JSON.parse(written))).toEqual(synced.ecosystem)
})

test('the committed ecosystem.json passes the shape check', () => {
  const text = readFileSync(`${site}ecosystem.json`, 'utf8')
  expect(text.endsWith('\n')).toBe(true)
  expect(parseEcosystem(JSON.parse(text)).projects.length).toBeGreaterThan(0)
})

test('the committed ecosystem.json is exactly what a sync of its own data writes', () => {
  const text = readFileSync(`${site}ecosystem.json`, 'utf8')
  expect(serialize(parseEcosystem(JSON.parse(text)))).toBe(text)
})

// The docs CI job installs only docs/, so the root formatter is there only in a full checkout; the root `vp check`
// formats the committed file in CI either way.
const vp = join(root, 'node_modules/.bin/vp')
test.skipIf(!existsSync(vp))('the written file passes the formatter check', () => {
  const dir = mkdtempSync(join(root, 'docs/.ecosystem-fmt-'))
  try {
    const file = join(dir, 'ecosystem.json')
    writeFileSync(file, serialize(synced.ecosystem))
    const check = spawnSync(vp, ['fmt', '--check', file], { cwd: root, encoding: 'utf8' })
    expect(check.status, check.stdout + check.stderr).toBe(0)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('the sync rejects a file whose projects is missing or not a list', () => {
  for (const data of [
    { refreshedAt: fixture.refreshedAt },
    { refreshedAt: fixture.refreshedAt, projects: {} },
    { refreshedAt: fixture.refreshedAt, projects: 'none' },
    { refreshedAt: '1', projects: fixture.projects },
    null,
    [],
  ])
    expect(() => sync(data, banned)).toThrow(/expected \{ refreshedAt: <ISO 8601 date-time>, projects: \[\.\.\.\] \}/)
})

/** Runs the sync command on `data` with only the given pattern settings, never the maintainer's own. */
function runSync(data: unknown, env: Record<string, string>) {
  const dir = mkdtempSync(join(tmpdir(), 'ecosystem-'))
  try {
    const file = join(dir, 'projects.json')
    writeFileSync(file, JSON.stringify(data))
    return spawnSync(process.execPath, [`${site}scripts/ecosystem.ts`, file], {
      encoding: 'utf8',
      env: { PATH: process.env.PATH ?? '', HOME: dir, XDG_CONFIG_HOME: join(dir, 'config'), ...env },
    })
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

test('the sync command exits 1 on a malformed file and leaves ecosystem.json alone', () => {
  const before = readFileSync(`${site}ecosystem.json`, 'utf8')
  const run = runSync(
    { refreshedAt: fixture.refreshedAt, projects: null },
    { GPU_ENGINE_LEAK_PATTERN: `banned: ${banned.source}` },
  )
  expect(run.status).toBe(1)
  expect(run.stderr).toContain('ecosystem: wrote nothing.')
  expect(readFileSync(`${site}ecosystem.json`, 'utf8')).toBe(before)
})

test('the sync command exits 2 without a valid pattern, writes nothing and never prints the pattern', () => {
  const before = readFileSync(`${site}ecosystem.json`, 'utf8')
  const missing = runSync(fixture, {})
  expect(missing.status).toBe(2)
  expect(missing.stderr).toContain('ecosystem: wrote nothing. No banned-name pattern')
  expect(missing.stderr).toContain('GPU_ENGINE_LEAK_PATTERN')
  const invalid = runSync(fixture, { GPU_ENGINE_LEAK_PATTERN: 'banned: blorpton(\n' })
  expect(invalid.status).toBe(2)
  expect(invalid.stderr).toContain('ecosystem: wrote nothing. The banned-name pattern is invalid')
  expect(invalid.stdout + invalid.stderr).not.toContain('blorpton')
  expect(readFileSync(`${site}ecosystem.json`, 'utf8')).toBe(before)
})

test('the sync log names how many entries it dropped and their indexes, never their text', () => {
  const message = droppedMessage(synced.dropped)
  expect(message).toBe(
    `ecosystem: dropped 1 entry (projects[${synced.dropped[0]}]) whose record names a word pnpm leak bans`,
  )
  expect(banned.test(message)).toBe(false)
  for (const project of bannedEntries) expect(message).not.toContain(project.repo)
  expect(droppedMessage([0, 3])).toContain('dropped 2 entries (projects[0], projects[3])')
})

test('the shape check names each bad field', () => {
  const good = fixture.projects.find((project) => project.kind === 'model' && project.homepage !== null)
  if (!good) throw new Error('the fixture needs a model with a homepage')
  expect(entryProblems(good)).toEqual([])
  expect(entryProblems({ ...good, homepage: 'https://github.com/a/b' })).toEqual([expect.stringMatching(/^homepage: /)])
  expect(entryProblems({ ...good, kind: 'integration' })).toEqual([expect.stringMatching(/^integrates: /)])
  expect(entryProblems({ ...good, backends: ['webgpu', 'webgpu'] })).toEqual([expect.stringMatching(/^backends: /)])
  const { stats: _stats, ...noStats } = good
  expect(entryProblems({ ...noStats, extra: 1 })).toEqual(['missing keys: stats', 'unknown keys: extra'])
  expect(() => parseEcosystem({ ...fixture, projects: [good, { ...good, params: -1 }] })).toThrow(
    /projects\[1\].*params: expected a positive integer or null[\s\S]*listed twice/,
  )
})

test('a homepage must be https, off github.com in any case or subdomain, and safe as a link destination', () => {
  const good = fixture.projects.find((project) => project.kind === 'model' && project.homepage !== null)
  if (!good) throw new Error('the fixture needs a model with a homepage')
  for (const homepage of [
    'https://github.com/a/b',
    'https://github.com',
    'https://GitHub.COM/a/b',
    'https://www.github.com/a',
    'https://gist.github.com/a/1',
    'https://user@github.com/a',
    'https://github.com./a',
    'https://example.com/?from=GitHub.com',
    'http://example.com',
    'javascript:alert(1)',
    'https://example.com/a)b',
    'https://example.com/(a',
    'https://example.com/a b',
    'https://example.com/a\tb',
    'https://example.com/<a>',
    'https://example.com/a\\b',
    'https://',
    'https:example.org',
    'https:/example.org',
    'HTTPS://example.org',
    'https://example.org%29.test/',
    'https://example.org%28.test/',
  ])
    expect(entryProblems({ ...good, homepage }), homepage).not.toEqual([])
  for (const homepage of ['https://user.github.io/app/', 'https://example.com/', 'https://example.com/a?b=c#d'])
    expect(entryProblems({ ...good, homepage }), homepage).toEqual([])
})

test('an npm name must follow the npm package-name rule and not name github.com', () => {
  const good = fixture.projects.find((project) => project.npm !== null)
  if (!good) throw new Error('the fixture needs an entry with an npm name')
  for (const npm of [
    'Upper',
    'a b',
    'x)[evil](https://evil.dev',
    'x"y',
    '.dot',
    '_under',
    '@scope',
    '@scope/a/b',
    'a/b',
    'github.com',
    'a'.repeat(215),
  ])
    expect(entryProblems({ ...good, npm }), npm).toEqual([expect.stringMatching(/^npm: /)])
  for (const npm of ['gpu-time', '@scope/pkg.js', 'a_b~c']) expect(entryProblems({ ...good, npm }), npm).toEqual([])
})

test('no printed field may name github.com, in any case', () => {
  const good = fixture.projects.find((project) => project.kind === 'model')
  if (!good) throw new Error('the fixture needs a model')
  for (const field of ['name', 'description', 'precision'] as const)
    expect(entryProblems({ ...good, [field]: 'see GitHub.com/a/b' })).toEqual([
      `${field}: names github.com, which the site never shows`,
    ])
  expect(entryProblems({ ...good, repo: 'a/github.com' })).toEqual([
    'repo: names github.com, which the site never shows',
  ])
})

test('a stats date must be an ISO 8601 date-time', () => {
  const good = fixture.projects.find((project) => project.stats.pushedAt !== null)
  if (!good) throw new Error('the fixture needs a pushed date')
  for (const pushedAt of ['1', '2026', '2026-11-22', 'Nov 22 2026', '2026-11-22T10:00', '2026-13-40T10:00:00Z'])
    expect(entryProblems({ ...good, stats: { ...good.stats, pushedAt } }), pushedAt).toEqual([
      expect.stringMatching(/^stats: /),
    ])
  for (const pushedAt of ['2026-11-22T10:00:00Z', '2026-11-22T10:00:00.123Z', '2026-11-22T10:00:00+02:00'])
    expect(entryProblems({ ...good, stats: { ...good.stats, pushedAt } }), pushedAt).toEqual([])
})

test('the page escapes Markdown, HTML and component syntax and folds every line break', () => {
  const time = synced.ecosystem.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  const hostile = {
    ...time,
    name: '**bold** <b>x</b> [a](https://evil.dev)',
    description:
      'one\r\ntwo\rthree\nfour :badge[x]{color=red} <script>alert(1)</script> `c` &amp; # h | t | https://evil.dev',
    precision: '<img src=x onerror=alert(1)>',
    homepage: null,
    npm: null,
    icon: null,
  }
  expect(entryProblems(hostile)).toEqual([])
  const out = renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: [hostile] })
  const item = out.slice(out.indexOf('\n- **'))
  expect(item).toContain(`- **${escapeText(hostile.name)}**`)
  expect(item).toContain('one two three four \\:badge\\[x\\]\\{color\\=red\\} \\<script\\>')
  expect(item).toContain('\\`c\\` \\&amp; \\# h \\| t \\| https\\://evil.dev')
  expect(item).toContain('\\<img src\\=x onerror\\=alert\\(1\\)\\>')
  expect(item).not.toMatch(/\r/)
  expect(item.split('\n').filter((line) => line !== '')).toHaveLength(2)
  // Outside the escapes, the item has only the page's own syntax: one strong name, one code slug and three badges.
  const bare = item.replaceAll(/\\[\s\S]/g, '')
  const badge = [':', '[', ']']
  expect(bare.match(/[<>[\]()`*{}:]/g)).toEqual(['*', '*', '*', '*', '`', '`', ':', ...badge, ...badge, ...badge])
})

test('the page renders every kept entry with its repository slug as text', () => {
  for (const project of synced.ecosystem.projects) {
    expect(page).toContain(`**${escapeText(project.name)}** \`${project.repo}\``)
    expect(page).toContain(escapeText(project.description))
  }
})

test('the page has no github.com link and no entry the sync dropped', () => {
  expect(page).not.toContain('github.com')
  expect(banned.test(page)).toBe(false)
  for (const project of bannedEntries) expect(page).not.toContain(`\`${project.repo}\``)
})

test('an entry with no homepage and no npm renders with no links', () => {
  const bare = synced.ecosystem.projects.find((project) => project.homepage === null && project.npm === null)
  if (!bare) throw new Error('the fixture needs an entry with no links')
  const at = page.indexOf(`- **${bare.name}** \`${bare.repo}\``)
  const item = page.slice(at, page.indexOf('\n- ', at + 1) === -1 ? undefined : page.indexOf('\n- ', at + 1))
  expect(item).not.toContain('](')
  expect(item).not.toContain('none')
})

test('each category is a list of two-line entries, with no table and no n/a', () => {
  expect(page).not.toMatch(/^\|/m)
  expect(page).not.toContain('n/a')
  expect(page).toContain(
    [
      '- ![](/ecosystem/arikchakma--gpu-time.svg){width="20" height="20" alt="" zoom="false" :zoom="false"} **gpu-time** `arikchakma/gpu-time`: Parses English dates, times and recurrence rules into structured values, on CPU or WebGPU. [Demo](https://gpu-time.example.dev/), [npm](https://www.npmjs.com/package/gpu-time)\\',
      '  :badge[41K params] :badge[30.7 kB int6 weights] :badge[WebGPU with CPU fallback]',
    ].join('\n'),
  )
  expect(page).toContain('\n  :badge[98K params] :badge[73.5 kB int6 weights] :badge[WebGPU with CPU fallback]\n')
  expect(page).toContain('\n  :badge[uses gpu-time] :badge[WebGPU with CPU fallback]\n')
  // Stars, downloads and push dates stay in ecosystem.json; the page shows none of them.
  expect(page).not.toMatch(/\bstars?\b|downloads|last push/)
})

test('unknown facts are left out of an entry', () => {
  const time = synced.ecosystem.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  const unknown = {
    ...time,
    params: null,
    weightsBytes: null,
    precision: null,
    homepage: null,
    npm: null,
    stats: { ...time.stats, stars: null, pushedAt: null },
  }
  const bare = renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: [unknown] })
  expect(bare).toContain(`${time.description}\\\n  :badge[WebGPU with CPU fallback]\n`)
})

test('the page links homepages and npm pages, groups by category and lists integrations', () => {
  for (const project of synced.ecosystem.projects) {
    if (project.homepage)
      expect(page).toContain(`[${project.kind === 'toolkit' ? 'Docs' : 'Demo'}](${new URL(project.homepage).href})`)
    if (project.npm) expect(page).toContain(`[npm](https://www.npmjs.com/package/${project.npm})`)
  }
  expect(page).toMatch(/^## Code models$/m)
  expect(page).toMatch(/^## Language models$/m)
  expect(page).toMatch(/^## Toolkits$/m)
  expect(page).toMatch(/^## Integrations$/m)
  const integrations = page.slice(page.indexOf('## Integrations'))
  for (const project of synced.ecosystem.projects.filter((entry) => entry.kind === 'integration'))
    expect(integrations).toContain(`\`${project.repo}\``)
})

test('the page has search frontmatter and a data-driven intro', () => {
  expect(page).toMatch(/^---\ntitle: "Tiny WebGPU models"\ndescription: "[^"]+"\n/)
  expect(page).toMatch(
    /\n\n2 tiny models that run in the browser on WebGPU or the CPU, 1 toolkit for building them and 1 integration that ships them in apps, with weights from 30.7 kB to 73.5 kB\./,
  )
  // No en or em dash (U+2013, U+2014) on the page.
  for (const dash of [0x2013, 0x2014]) expect(page).not.toContain(String.fromCharCode(dash))
})

test('runs-on names WebGPU first and any other backend as its fallback', () => {
  expect(runsOn(['webgpu'])).toBe('WebGPU')
  expect(runsOn(['webgpu', 'cpu'])).toBe('WebGPU with CPU fallback')
  expect(runsOn(['webgpu', 'cpu', 'wasm'])).toBe('WebGPU with CPU or WebAssembly fallback')
  expect(runsOn(['cpu'])).toBe('CPU')
  expect(runsOn(['cpu', 'wasm'])).toBe('CPU or WebAssembly')
})

test('an archived project gets a warning badge, and every badge parses as a badge component', async () => {
  const time = synced.ecosystem.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  const archived = { ...time, stats: { ...time.stats, archived: true } }
  const markdown = renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: [archived] })
  expect(markdown).toContain(':badge[WebGPU with CPU fallback] :badge[archived]{color="warning"}')
  const html = await renderHtml(markdown)
  expect(html).not.toContain(':badge')
  expect([...html.matchAll(/<badge\b/g)]).toHaveLength(4)
})

test('a homepage renders through the docs Markdown parser as its absolute URL with the query intact', async () => {
  const good = fixture.projects.find((project) => project.kind === 'model' && project.homepage !== null)
  if (!good) throw new Error('the fixture needs a model with a homepage')
  const base = synced.ecosystem.projects.find((project) => project.kind === 'model')
  if (!base) throw new Error('the fixture needs a model')
  for (const homepage of ['https://example.org/', 'https://example.org/app?a=1&copy=2&lt=3#top']) {
    const project: Project = { ...base, homepage, npm: null }
    const html = await renderHtml(renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: [project] }))
    const hrefs = [...html.matchAll(/href="([^"]*)"/g)].map((match) => (match[1] ?? '').replaceAll('&amp;', '&'))
    expect(hrefs).toContain(new URL(homepage).href)
  }
})

test('a date-time must name a real calendar date and time', () => {
  for (const refreshedAt of [
    '2026-02-30T08:00:00Z',
    '2026-13-01T08:00:00Z',
    '2026-11-31T08:00:00Z',
    '2026-11-22T24:00:00Z',
    '2026-11-22T10:60:00Z',
    '2026-11-22T10:00:60Z',
  ])
    expect(() => sync({ ...fixture, refreshedAt }, banned), refreshedAt).toThrow(/ISO 8601/)
  for (const refreshedAt of ['2028-02-29T08:00:00Z', '2026-11-22T23:59:59.999+05:30'])
    expect(sync({ ...fixture, refreshedAt }, banned).ecosystem.refreshedAt).toBe(refreshedAt)
})

test('the sync drops a record by any line it takes in docs/ecosystem.json, as pnpm leak reads it', () => {
  const anchored = /^\s+"description": "parses english/i
  const time = fixture.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  expect(anchored.test(JSON.stringify(time))).toBe(false)
  const result = sync(fixture, anchored)
  expect(result.ecosystem.projects.some((project) => project.repo === 'arikchakma/gpu-time')).toBe(false)
  for (const line of serialize(result.ecosystem).split('\n')) expect(anchored.test(line), line).toBe(false)
})

test('the sync writes nothing when the pattern matches a line outside every record', () => {
  for (const pattern of [/^ {4}\},$/, /^\s+"refreshedAt"/, /^\{$/])
    expect(() => sync(fixture, pattern), String(pattern)).toThrow(/outside any dropped record match/)
})

test('the sync checks both homepage forms for banned names and stores only canonical URLs', () => {
  const base = fixture.projects.find((project) => project.kind === 'model' && project.homepage !== null)
  if (!base) throw new Error('the fixture needs a model with a homepage')
  const plain = { ...base, repo: 'example-org/plain', homepage: 'https://Example.com', icon: null }
  const encoded = { ...base, repo: 'example-org/encoded', homepage: 'https://bl%6Frpton.test/', icon: null }
  const unicode = { ...base, repo: 'example-org/unicode', homepage: 'https://bücher.example/', icon: null }
  const dotSegment = { ...base, repo: 'example-org/path', homepage: 'https://example.com/blorpton/../', icon: null }
  const result = sync({ ...fixture, projects: [unicode, plain, encoded, dotSegment] }, /blorpton|bücher/i)
  expect(result.dropped).toEqual([0, 2, 3])
  expect(result.ecosystem.projects.map((project) => project.homepage)).toEqual(['https://example.com/'])
  expect(entryProblems({ ...base, homepage: 'https://Example.com' })).toEqual([expect.stringMatching(/^homepage: /)])
})

test('icon sync rejects a line-anchored SVG match before checking the resulting snapshot', () => {
  const project = fixture.projects.find((entry) => entry.icon?.endsWith('.svg'))
  if (!project) throw new Error('the fixture needs an SVG icon')
  const data = { ...fixture, projects: [project] }
  const bytes = new TextEncoder().encode(
    '<svg xmlns="http://www.w3.org/2000/svg">\n  <title>synthetic-label</title>\n  <rect width="32" height="32"/>\n</svg>',
  )
  const anchored = /^  <title>synthetic-label<\/title>$/i
  const result = syncIcons(sync(data, anchored).ecosystem, () => bytes, anchored)
  expect(result.files.size).toBe(0)
  expect(result.ecosystem.projects[0]?.icon).toBeNull()

  const finalPattern = /^\s+"icon": null,?$/i
  const initial = sync(data, finalPattern).ecosystem
  expect(() => syncIcons(initial, () => null, finalPattern)).toThrow(/outside any dropped record match/)
})

test('an icon path must be icons/<owner>--<repo>.<ext> for the entry repo', () => {
  const time = fixture.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  expect(entryProblems({ ...time, icon: null })).toEqual([])
  for (const icon of ['icons/arikchakma--gpu-time.png', 'icons/arikchakma--gpu-time.svg'])
    expect(entryProblems({ ...time, icon })).toEqual([])
  for (const icon of [
    'icons/other--repo.png',
    'icons/arikchakma--gpu-time.html',
    '../icons/arikchakma--gpu-time.png',
    'https://evil.dev/arikchakma--gpu-time.png',
    'icons/arikchakma--gpu-time.png){onerror=x}',
  ])
    expect(entryProblems({ ...time, icon })).toEqual([expect.stringMatching(/^icon: /)])
})

test('the sync publishes only served images, leaves out the rest and nulls their icon', () => {
  const svg = (body: string) =>
    new TextEncoder().encode(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">${body}</svg>`.padEnd(80))
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, ...new Array(80).fill(0)])
  const base = synced.ecosystem.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!base) throw new Error('the fixture needs gpu-time')
  const entry = (owner: string, ext: string) => ({
    ...base,
    repo: `${owner}/x`,
    icon: `icons/${owner}--x.${ext}`,
  })
  const files: Record<string, Uint8Array> = {
    'icons/good--x.svg': svg('<rect width="32" height="32"/>'),
    'icons/raster--x.png': png,
    'icons/script--x.svg': svg('<script>alert(1)</script>'),
    'icons/named--x.svg': svg('<title>blorpton</title><rect/>'),
    'icons/lies--x.png': svg('<rect/>'),
  }
  const projects = ['good:svg', 'raster:png', 'script:svg', 'named:svg', 'lies:png', 'gone:png'].map((spec) => {
    const [owner = '', ext = ''] = spec.split(':')
    return entry(owner, ext)
  })
  const result = syncIcons({ refreshedAt: fixture.refreshedAt, projects }, (icon) => files[icon] ?? null, banned)
  expect([...result.files.keys()]).toEqual(['good--x.svg', 'raster--x.png'])
  expect(result.rejected).toBe(4)
  expect(result.ecosystem.projects.map((project) => project.icon)).toEqual([
    'icons/good--x.svg',
    'icons/raster--x.png',
    null,
    null,
    null,
    null,
  ])
  const page = renderEcosystem(result.ecosystem)
  expect(page).toContain(
    '- ![](/ecosystem/good--x.svg){width="20" height="20" alt="" zoom="false" :zoom="false"} **gpu-time**',
  )
  expect(page.match(/!\[\]\(/g)).toHaveLength(2)
})

test('SVG icons accept only passive XML and local color styles', () => {
  const svg = (body: string) => `<svg xmlns="http://www.w3.org/2000/svg">${body}</svg>`
  expect(isSafeSvg(svg('<style>.mark { fill: #fff; }</style><rect class="mark" width="32"/>'))).toBe(true)
  for (const body of [
    '<?catalog-note example?><rect/>',
    '<rect data-extra="ignored"/>',
    '<rect fill="&#35;fff"/>',
    '<style>.mark { font-weight: bold; }</style><rect/>',
    '<g><rect></g>',
  ]) {
    expect(isSafeSvg(svg(body)), body).toBe(false)
  }
})

test('an icon renders through the docs Markdown parser as a 20px image', async () => {
  const time = synced.ecosystem.projects.find((project) => project.repo === 'arikchakma/gpu-time')
  if (!time) throw new Error('the fixture needs gpu-time')
  const html = await renderHtml(renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: [time] }))
  expect(html).toMatch(/<img[^>]*src="\/ecosystem\/arikchakma--gpu-time\.svg"/)
  expect(html).toMatch(/<img[^>]*width="20"/)
  expect(html).toMatch(/<img[^>]*alt=""/)
  expect(html).toMatch(/<img[^>]*zoom="false"/)
})
