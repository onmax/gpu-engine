// Builds the node_modules snapshot that the /playground WebContainer mounts: typescript, and gpu-engine as type
// declarations only. gpu-engine is private, so none of its JavaScript may reach the browser; the playground only
// typechecks. Run after `pnpm library`, which builds the library dist/ with `vp pack`.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { createNodeModulesSnapshot, packSnapshot } from '@vite-hub/web-container/snapshot'
import { sealedPaths } from './sealed.ts'

const site = fileURLToPath(new URL('../', import.meta.url))
const library = `${site}../`
const lockPath = `${site}playground/package-lock.json`
const outDir = `${site}public/_playground/`
const manifestPath = `${outDir}snapshot.json`
const work = `${site}node_modules/.cache/playground/`
const types = `${work}types/`

const leaked = sealedPaths(`${site}examples`)
if (leaked.length > 0) throw new Error(`examples/ must not contain data/test/ (AGENTS.md). Found: ${leaked.join(', ')}`)

const dist = `${library}dist/`
const declarations = existsSync(dist)
  ? readdirSync(dist)
      .filter((file) => file.endsWith('.d.mts'))
      .toSorted()
  : []
if (!declarations.includes('index.d.mts') || !declarations.includes('harness.d.mts')) {
  throw new Error('The library dist/ has no index.d.mts or harness.d.mts. Run `pnpm library` first.')
}

// The library's package.json with every entry pointing at its declarations, and no `main`, `bin` or JavaScript file.
const source = JSON.parse(readFileSync(`${library}package.json`, 'utf8'))
const typesManifest = {
  name: source.name,
  version: source.version,
  license: source.license,
  type: 'module',
  types: './dist/index.d.mts',
  exports: {
    '.': { types: './dist/index.d.mts' },
    './harness': { types: './dist/harness.d.mts' },
  },
}

const templateManifest = readFileSync(`${site}playground/template/package.json`, 'utf8')
const lockfile = existsSync(lockPath) ? readFileSync(lockPath, 'utf8') : undefined
const key = createHash('sha256')
  .update(templateManifest)
  .update(lockfile ?? '')
  .update(JSON.stringify(typesManifest))
  .update(declarations.map((file) => `${file}\0${readFileSync(`${dist}${file}`, 'utf8')}`).join('\0'))
  .digest('hex')

const previous = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, 'utf8')) : undefined
if (previous?.key === key && previous.parts.every((part: string) => existsSync(`${site}public${part}`))) {
  console.log('playground: snapshot is up to date')
  process.exit(0)
}

rmSync(work, { recursive: true, force: true })
mkdirSync(`${types}dist`, { recursive: true })
writeFileSync(`${types}package.json`, JSON.stringify(typesManifest, null, 2))
for (const file of declarations) copyFileSync(`${dist}${file}`, `${types}dist/${file}`)
const tarball = execFileSync('npm', ['pack', types, '--ignore-scripts', '--pack-destination', work, '--silent'], {
  encoding: 'utf8',
})
  .trim()
  .split('\n')
  .at(-1)
const manifest = JSON.parse(templateManifest)
manifest.dependencies = { ...manifest.dependencies, 'gpu-engine': `file:${tarball}` }
writeFileSync(`${work}package.json`, JSON.stringify(manifest, null, 2))

const result = await createNodeModulesSnapshot({ dir: work, lockfile, frozenLockfile: false })
if (result.lockfile !== lockfile) writeFileSync(lockPath, result.lockfile)

// The installed package is what the snapshot holds. Anything in it but declarations and package.json fails the build.
const installed: string[] = []
const walk = (dir: string, prefix: string) => {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) walk(`${dir}${entry.name}/`, `${prefix}${entry.name}/`)
    else installed.push(`${prefix}${entry.name}`)
  }
}
walk(`${work}node_modules/gpu-engine/`, '')
const unexpected = installed.filter((file) => file !== 'package.json' && !file.endsWith('.d.mts'))
if (unexpected.length > 0)
  throw new Error(`node_modules/gpu-engine must hold only declarations. Found: ${unexpected.join(', ')}`)

const parts = packSnapshot(result.snapshot)
const sha256 = createHash('sha256').update(Buffer.concat(parts)).digest('hex')
mkdirSync(outDir, { recursive: true })
for (const file of readdirSync(outDir)) rmSync(`${outDir}${file}`)
const urls = parts.map((part, index) => {
  const name = `modules.${sha256.slice(0, 12)}.${index}.bin`
  writeFileSync(`${outDir}${name}`, part)
  return `/_playground/${name}`
})
writeFileSync(manifestPath, JSON.stringify({ key, sha256, parts: urls }, null, 2))
rmSync(work, { recursive: true, force: true })
console.log(
  `playground: snapshot ${sha256.slice(0, 12)}, ${parts.length} part(s), ${(parts.reduce((sum, part) => sum + part.length, 0) / 1e6).toFixed(1)} MB, gpu-engine as ${installed.length} declaration files`,
)
