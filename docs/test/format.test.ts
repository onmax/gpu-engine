// The list repository and the gpu-engine docs site hold the same file; only the line that imports `test` differs.
import assert from 'node:assert/strict'
import { test } from 'vitest'
import { formatBytes, formatCount } from '../scripts/format.ts'

test('counts under 1000 print exactly', () => {
  assert.equal(formatCount(0), '0')
  assert.equal(formatCount(7), '7')
  assert.equal(formatCount(999), '999')
})

test('counts under 100K print one decimal K, dropping a trailing .0', () => {
  assert.equal(formatCount(1000), '1K')
  assert.equal(formatCount(6480), '6.5K')
  assert.equal(formatCount(12_480), '12.5K')
  assert.equal(formatCount(41_000), '41K')
  assert.equal(formatCount(50_700), '50.7K')
  assert.equal(formatCount(99_940), '99.9K')
})

test('counts from 100K to under 1M print integer K', () => {
  assert.equal(formatCount(100_000), '100K')
  assert.equal(formatCount(154_321), '154K')
  assert.equal(formatCount(245_100), '245K')
  assert.equal(formatCount(999_499), '999K')
})

test('counts from 1M print one decimal M, dropping a trailing .0', () => {
  assert.equal(formatCount(999_500), '1M')
  assert.equal(formatCount(1_000_000), '1M')
  assert.equal(formatCount(1_049_000), '1M')
  assert.equal(formatCount(4_724_892), '4.7M')
})

test('weights print bytes / 1000 as kB, one decimal under 100 kB and integer from there', () => {
  assert.equal(formatBytes(512), '512 B')
  assert.equal(formatBytes(1000), '1 kB')
  assert.equal(formatBytes(30_720), '30.7 kB')
  assert.equal(formatBytes(49_180), '49.2 kB')
  assert.equal(formatBytes(99_940), '99.9 kB')
  assert.equal(formatBytes(100_000), '100 kB')
  assert.equal(formatBytes(239_000), '239 kB')
  assert.equal(formatBytes(960_512), '961 kB')
  assert.equal(formatBytes(999_500), '1 MB')
  assert.equal(formatBytes(1_572_864), '1.6 MB')
})
