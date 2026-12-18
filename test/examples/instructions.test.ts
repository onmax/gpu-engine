// Every example in `examples/<head>/` was made by `gpu-engine new` (SPEC.md section 12), so its agent instructions are
// the ones `new` writes today for its name and head: `AGENTS.md` from the templates.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'
import { renderPackage } from '../../src/harness/scaffold.ts'
import type { HeadKind } from '../../src/harness/scaffold.ts'

const repo = join(import.meta.dirname, '../..')
const heads: readonly HeadKind[] = ['tag', 'pooled', 'retrieve']

describe('the agent instructions of every example', () => {
  it.each(heads)('%s: AGENTS.md matches what `new` writes for its name', async (head) => {
    const dir = join(repo, 'examples', head)
    const manifest: { readonly name: string } = JSON.parse(await readFile(join(dir, 'package.json'), 'utf8'))
    const rendered = new Map(await renderPackage(manifest.name, head))
    expect(await readFile(join(dir, 'AGENTS.md'), 'utf8'), `examples/${head}/AGENTS.md`).toBe(rendered.get('AGENTS.md'))
  })
})
