import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'
import { banned } from '../../scripts/banned.ts'
import { renderEcosystem } from '../scripts/ecosystem-page.ts'
import { entryProblems, parseEcosystem, type Project, serialize, sync } from '../scripts/ecosystem.ts'

const site = fileURLToPath(new URL('../', import.meta.url))
const fixture = JSON.parse(readFileSync(`${site}test/fixtures/projects.json`, 'utf8')) as {
  refreshedAt: string
  projects: Project[]
}
const bannedEntries = fixture.projects.filter((project) => banned.test(JSON.stringify(project)))
const synced = sync(fixture)
const page = renderEcosystem(synced.ecosystem)

test('the fixture holds a banned entry, an integration and an entry with no homepage and no npm', () => {
  expect(bannedEntries).toHaveLength(1)
  expect(fixture.projects.some((project) => project.kind === 'integration')).toBe(true)
  expect(fixture.projects.some((project) => project.homepage === null && project.npm === null)).toBe(true)
})

test('the sync drops the banned entry, keeps the rest in order and logs the dropped slug', () => {
  expect(synced.dropped).toEqual(bannedEntries.map((project) => project.repo))
  expect(synced.ecosystem.projects).toEqual(fixture.projects.filter((project) => !bannedEntries.includes(project)))
  expect(synced.ecosystem.refreshedAt).toBe(fixture.refreshedAt)
})

test('the fixture round-trips through the shape check and the written file', () => {
  const written = serialize(synced.ecosystem)
  expect(written.endsWith('}\n')).toBe(true)
  expect(written).toContain('\n  "projects": [\n')
  expect(parseEcosystem(JSON.parse(written))).toEqual(synced.ecosystem)
})

test('the committed ecosystem.json passes the shape check and names no banned word', () => {
  const text = readFileSync(`${site}ecosystem.json`, 'utf8')
  expect(text.endsWith('\n')).toBe(true)
  expect(banned.test(text)).toBe(false)
  expect(parseEcosystem(JSON.parse(text)).projects.length).toBeGreaterThan(0)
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

test('the page renders every kept entry with its repository slug as text', () => {
  for (const project of synced.ecosystem.projects) {
    expect(page).toContain(`**${project.name}** \`${project.repo}\``)
    expect(page).toContain(project.description)
  }
})

test('the page has no github.com link and no banned entry, even when given one', () => {
  expect(page).not.toContain('github.com')
  const unfiltered = renderEcosystem({ refreshedAt: fixture.refreshedAt, projects: fixture.projects })
  expect(banned.test(unfiltered)).toBe(false)
  for (const project of bannedEntries) expect(unfiltered).not.toContain(project.description)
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
      '- **gpu-time** `arikchakma/gpu-time`: Parses English dates, times and recurrence rules into structured values, on CPU or WebGPU.\\',
      '  41K params, 30.7 kB int6, WebGPU and CPU. 217 stars, last push 2026-11-19. [demo](https://gpu-time.example.dev), [npm](https://www.npmjs.com/package/gpu-time)',
    ].join('\n'),
  )
  expect(page).toContain('\n  98K params, 73.5 kB int6, WebGPU and CPU. 1.2K stars, last push 2026-11-18.\n')
  expect(page).toContain('\n  Integrates gpu-time, WebGPU and CPU. 38 stars, last push 2026-11-10. [demo]')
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
  expect(bare).toContain(`${time.description}\\\n  WebGPU and CPU.\n`)
})

test('the page links homepages and npm pages, groups by category and lists integrations', () => {
  for (const project of synced.ecosystem.projects) {
    if (project.homepage) expect(page).toContain(`[demo](${project.homepage})`)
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

test('the page has search frontmatter, a data-driven intro and the refresh date', () => {
  expect(page).toMatch(/^---\ntitle: "Tiny WebGPU models"\ndescription: "[^"]+"\n/)
  expect(page).toContain('Stats refreshed 2026-11-22.')
  expect(page).toMatch(
    /\n\n2 tiny models that run in the browser on WebGPU or the CPU, 1 toolkit for building them and 1 integration that ships them in apps, with weights from 30.7 kB to 73.5 kB\./,
  )
  // No en or em dash (U+2013, U+2014) on the page.
  for (const dash of [0x2013, 0x2014]) expect(page).not.toContain(String.fromCharCode(dash))
})
