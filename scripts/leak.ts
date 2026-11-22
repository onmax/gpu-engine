// `pnpm leak`: fails when a tracked or untracked file names something that must stay out of this repository.
// The names themselves are not written here: the pattern comes from GPU_ENGINE_LEAK_PATTERN (a GitHub Actions secret
// in CI) or, when that is unset, from $XDG_CONFIG_HOME/gpu-engine/leak-pattern (~/.config by default). Its lines:
//   banned: <regex>              required, matched case-insensitively against every line
//   docs-code-allowed: <regex>   optional, removed from lines of docs/ files that are not Markdown before matching,
//                                because the docs site's code and config import its tooling while its pages may not
// Blank lines and lines starting with # are ignored. GPU_ENGINE_LEAK_SKIP=1 turns a missing pattern into a notice
// outside CI; in CI (CI set) a missing pattern always fails.

import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

const file = join(process.env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'gpu-engine', 'leak-pattern')

function fail(message: string): never {
  process.stderr.write(`leak check: ${message}\n`)
  process.exit(2)
}

function source(): string | undefined {
  if (process.env.GPU_ENGINE_LEAK_PATTERN) return process.env.GPU_ENGINE_LEAK_PATTERN
  if (existsSync(file)) return readFileSync(file, 'utf8')
  return undefined
}

/** Compiles one regex without echoing it: an error message from `new RegExp` would print the banned names. */
function compile(key: string, body: string, flags: string): RegExp {
  try {
    return new RegExp(body, flags)
  } catch {
    return fail(`the ${key} line of the pattern is not a valid regular expression`)
  }
}

function parse(text: string): { banned: RegExp; allowed: RegExp | undefined } {
  let banned: RegExp | undefined
  let allowed: RegExp | undefined
  for (const [index, raw] of text.split('\n').entries()) {
    const line = raw.trim()
    if (line === '' || line.startsWith('#')) continue
    const colon = line.indexOf(':')
    const key = colon === -1 ? '' : line.slice(0, colon).trim()
    const body = line.slice(colon + 1).trim()
    if (key === 'banned') banned = compile(key, body, 'i')
    else if (key === 'docs-code-allowed') allowed = compile(key, body, 'gi')
    else fail(`line ${index + 1} of the pattern is not "banned: <regex>" or "docs-code-allowed: <regex>"`)
  }
  if (!banned) return fail('the pattern has no "banned: <regex>" line')
  return { banned, allowed }
}

const text = source()
if (text === undefined) {
  if (process.env.GPU_ENGINE_LEAK_SKIP === '1' && !process.env.CI) {
    process.stderr.write(`leak check: skipped, no pattern in GPU_ENGINE_LEAK_PATTERN or ${file}\n`)
    process.exit(0)
  }
  fail(
    `no pattern. Set GPU_ENGINE_LEAK_PATTERN or write ${file} (ask the maintainer for it). ` +
      'Outside CI, GPU_ENGINE_LEAK_SKIP=1 skips the check.',
  )
}

const { banned, allowed } = parse(text)
const isSiteCode = (path: string) => path.startsWith('docs/') && !path.endsWith('.md')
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
