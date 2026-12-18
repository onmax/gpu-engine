// `pnpm leak`: fails when a tracked or untracked file names something that must stay out of this repository.
// The names themselves are not written here: scripts/leak-pattern.ts reads the pattern from GPU_ENGINE_LEAK_PATTERN or
// $XDG_CONFIG_HOME/gpu-engine/leak-pattern and describes its format. GPU_ENGINE_LEAK_SKIP=1 turns a missing pattern
// into a notice outside CI; in CI (CI set) a missing pattern always fails.

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { loadLeakPattern } from './leak-pattern.ts'

function fail(message: string): never {
  process.stderr.write(`leak check: ${message}\n`)
  process.exit(2)
}

const pattern = loadLeakPattern()
if (pattern.status === 'missing') {
  if (process.env.GPU_ENGINE_LEAK_SKIP === '1' && !process.env.CI) {
    process.stderr.write(`leak check: skipped, no pattern in GPU_ENGINE_LEAK_PATTERN or ${pattern.file}\n`)
    process.exit(0)
  }
  fail(
    `no pattern. Set GPU_ENGINE_LEAK_PATTERN or write ${pattern.file} (ask the maintainer for it). ` +
      'Outside CI, GPU_ENGINE_LEAK_SKIP=1 skips the check.',
  )
}
if (pattern.status === 'invalid') fail(pattern.reason)

const { banned, allowed } = pattern
// docs/ecosystem.json and the logos the sync copies to docs/public/ecosystem/ are not site code: the Ecosystem page
// publishes them, so they get no docs-code exception.
const isSiteCode = (path: string) =>
  path.startsWith('docs/') &&
  !path.endsWith('.md') &&
  path !== 'docs/ecosystem.json' &&
  !path.startsWith('docs/public/ecosystem/')
const isLockfile = (path: string) => /(^|\/)(pnpm-lock\.yaml|package-lock\.json)$/.test(path)

const listed = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '-z'], {
  encoding: 'utf8',
})
const paths = listed.split('\0').filter((path) => path !== '' && !isLockfile(path))

let hits = 0
for (const path of paths) {
  if (!existsSync(path) || !statSync(path).isFile()) continue
  const content = readFileSync(path, 'utf8')
  if (content.includes('\0')) continue
  for (const [index, line] of content.split('\n').entries()) {
    if (!banned.test(allowed && isSiteCode(path) ? line.replaceAll(allowed, '') : line)) continue
    hits++
    process.stdout.write(`${path}:${index + 1}: ${line.trim()}\n`)
  }
}

if (hits > 0) {
  process.stderr.write(`leak check: ${hits} line(s) name something banned in this repository\n`)
  process.exitCode = 1
}
