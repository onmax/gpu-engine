import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'vitest'
import { COPY_TARGETS, isCopyTarget } from '../shared/copy-clicks.ts'

test('the counted copy buttons are the hero tabs, agents and humans', () => {
  assert.deepEqual(COPY_TARGETS, ['agents', 'humans'])
  const hero = readFileSync(new URL('../app/components/content/ProductHero.vue', import.meta.url), 'utf8')
  for (const target of COPY_TARGETS) assert.match(hero, new RegExp(`slot: '${target}'`))
})

test('only a tab name is counted', () => {
  assert.equal(isCopyTarget('agents'), true)
  assert.equal(isCopyTarget('humans'), true)
  for (const name of ['Agents', 'agents ', '', 'links', '__proto__', 'toString', undefined, null, 1]) {
    assert.equal(isCopyTarget(name), false, String(name))
  }
})

test('the count stores the tab and its count, nothing about the visitor', () => {
  const sql = readFileSync(
    new URL('../server/databases/default/migrations/20261130194125_copy_clicks/migration.sql', import.meta.url),
    'utf8',
  )
  const columns = [...sql.matchAll(/^\s*`(\w+)`/gm)].map((match) => match[1])
  assert.deepEqual(columns, ['target', 'count'])
})
