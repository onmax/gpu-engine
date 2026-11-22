import { readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'
import { sealedPaths } from '../scripts/sealed.ts'

const examples = fileURLToPath(new URL('../examples/', import.meta.url))
const template = fileURLToPath(new URL('../playground/', import.meta.url))

test('the examples exist, so the next test checks real folders', () => {
  const names = readdirSync(examples, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
  expect(names).toEqual(expect.arrayContaining(['color', 'intent', 'time-tags']))
})

// AGENTS.md, playground rules: the examples must not contain files under data/test/, and the playground mounts them.
test('no example contains a data/test/ path', () => {
  expect(sealedPaths(examples)).toEqual([])
})

test('the playground template contains no data/test/ path', () => {
  expect(sealedPaths(template)).toEqual([])
})
