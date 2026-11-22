import { readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'

const template = fileURLToPath(new URL('../playground/template/', import.meta.url))

// The container gets gpu-engine as type declarations only, so its server must not import the library at run time.
test('the container server imports only node: modules and typescript', () => {
  const server = readFileSync(`${template}server.js`, 'utf8')
  const imports = [...server.matchAll(/^import .* from '([^']+)'$/gm)].map((match) => match[1])
  expect(imports.filter((name) => !name?.startsWith('node:') && name !== 'typescript')).toEqual([])
  expect(server).not.toMatch(/import\(/)
})

// SPEC sections 7 and 8: the playground never promotes and never touches the sealed test set.
test('the playground never runs promote or names data/test/', () => {
  for (const file of readdirSync(template)) {
    const text = readFileSync(`${template}${file}`, 'utf8')
    expect(text).not.toMatch(/promote/)
    expect(text).not.toContain('data/test')
  }
})
