import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'
import { diagnostics } from '../../src/errors.ts'
import { body, dropRepoNotes, pages, render } from '../scripts/reference.ts'

const root = fileURLToPath(new URL('../', import.meta.url))
const read = (path: string) => readFileSync(`${root}${path}`, 'utf8')
const page = (source: string) => {
  const found = pages.find((entry) => entry.source === source)
  if (!found) throw new Error(`no page for ${source}`)
  return render(found, read(source))
}

test('the diagnostics page has every registry code with its why and fix', () => {
  const text = page('diagnostics.md')
  // The page says SPEC where the library says SPEC.md: the site's readers cannot open repository files.
  const site = (sentence: string) => sentence.replaceAll('SPEC.md', 'SPEC')
  const missing = Object.entries(diagnostics).filter(
    ([code, { why, fix }]) => !text.includes(`### ${code}\n\nWhy: ${site(why)}\n\nFix: ${site(fix)}`),
  )
  expect(missing.map(([code]) => code)).toEqual([])
})

test('the layer catalog page carries every line of docs/layers.md after its title', () => {
  const text = page('layers.md')
  // Lines with a link are rewritten by body(), which its own test covers; every other line arrives without its notes
  // for the library repository.
  const lines = read('layers.md')
    .split('\n')
    .slice(2)
    .filter((line) => line.trim() && !line.includes(']('))
  expect(lines.length).toBeGreaterThan(20)
  expect(lines.filter((line) => !text.includes(dropRepoNotes(line).replaceAll('SPEC.md', 'SPEC')))).toEqual([])
})

test('each reference page has the frontmatter @vite-hub/docs reads and no title heading', () => {
  for (const { source } of pages) {
    const text = page(source)
    expect(text).toMatch(
      /^---\ntitle: "[^"]+"\ndescription: "[^"]+"\nnavigation\.order: \d+\nicon: i-lucide-[\w-]+\n---\n\n/,
    )
    expect(text).not.toMatch(/^# /m)
  }
})

test('the reference pages link to no repository file and not to github.com', () => {
  for (const { source } of pages) {
    const text = page(source)
    expect(text).not.toContain('github.com')
    expect(text).not.toContain('SPEC.md')
    const targets = [...text.matchAll(/\]\(([^)\s]+)\)/g)].map((match) => match[1])
    expect(targets.filter((target) => !target?.startsWith('/') && !target?.startsWith('#'))).toEqual([])
  }
})

test('body turns links into the repository into their text and keeps site links', () => {
  expect(
    body(
      '# T\n\nSee [the spec](../SPEC.md), [ops](https://github.com/x/y/blob/main/src/kit/ops.ts) and [Status](/docs/start/status).',
    ),
  ).toBe('See the spec, ops and [Status](/docs/start/status).')
})

test('the reference pages drop the notes written for the library repository', () => {
  for (const { source } of pages) {
    const text = page(source)
    // How docs/diagnostics.md is generated, and which repository test proves a claim, mean nothing on the site.
    expect(text).not.toMatch(/do not edit by hand|pnpm docs:|`src\/errors\.ts`|`src\/runtime-errors\.ts`/)
    expect(text).not.toMatch(/\(`test\/[^`]*`[,)]/)
    expect(text).not.toContain('this repository')
  }
})
