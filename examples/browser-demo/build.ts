// `node build.ts`: bundles src/page.ts and everything it imports into dist/page.mjs, one module with no imports, with
// the bundler of `gpu-engine build`. Run `pnpm build` at the repository root first: the examples' decode steps import
// the built `gpu-engine`.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { bundle, licenceHeader } from '../../src/harness/build.ts'

const dir = import.meta.dirname
const { text, packages } = bundle(join(dir, 'src/page.ts'), dir)
const out = join(dir, 'dist/page.mjs')
mkdirSync(join(dir, 'dist'), { recursive: true })
writeFileSync(out, licenceHeader(packages) + text)
console.log(`wrote dist/page.mjs (${Buffer.byteLength(text)} bytes)`)
