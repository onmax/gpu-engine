// `node build.ts`: runs `gpu-engine build` in examples/tag and examples/retrieve, then bundles src/page.ts and
// everything it imports, those built packages included, into dist/page.mjs, one module with no imports, with the same
// bundler. Run `pnpm build` at the repository root first: the examples' entries import the built `gpu-engine`.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { build, bundle, licenceHeader } from '../../src/harness/build.ts'
import { loadProject } from '../../src/harness/project.ts'

const dir = import.meta.dirname
for (const example of ['tag', 'retrieve']) {
  for (const file of await build(await loadProject(join(dir, '..', example)))) {
    console.log(`examples/${example}: wrote ${file.path} (${file.bytes} bytes)`)
  }
}
const { text, packages } = bundle(join(dir, 'src/page.ts'), dir)
const out = join(dir, 'dist/page.mjs')
mkdirSync(join(dir, 'dist'), { recursive: true })
writeFileSync(out, licenceHeader(packages) + text)
console.log(`wrote dist/page.mjs (${Buffer.byteLength(text)} bytes)`)
