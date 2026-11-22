// The banned-name pattern that `pnpm leak` checks and the docs site's ecosystem sync filters by. The names themselves
// are not written in this repository: the pattern comes from GPU_ENGINE_LEAK_PATTERN (a GitHub Actions secret in CI)
// or, when that is unset, from $XDG_CONFIG_HOME/gpu-engine/leak-pattern (~/.config by default). Its lines:
//   banned: <regex>              required, matched case-insensitively against every line
//   docs-code-allowed: <regex>   optional, removed from lines of docs/ files that are not Markdown before matching,
//                                because the docs site's code and config import its tooling while its pages may not.
//                                docs/ecosystem.json is published content, so the exception never applies to it.
// Blank lines and lines starting with # are ignored. Importing this module runs nothing, and no result or message it
// returns contains the pattern.

import { existsSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

type Env = Record<string, string | undefined>

export interface LeakPattern {
  banned: RegExp
  allowed: RegExp | undefined
}

export type LoadedLeakPattern =
  | ({ status: 'ok' } & LeakPattern)
  | { status: 'missing'; file: string }
  | { status: 'invalid'; reason: string }

/** Where the pattern file lives when GPU_ENGINE_LEAK_PATTERN is unset. */
export function leakPatternFile(env: Env = process.env): string {
  return join(env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'gpu-engine', 'leak-pattern')
}

/** Compiles one regex without echoing it: an error message from `new RegExp` would print the banned names. */
function compile(body: string, flags: string): RegExp | undefined {
  try {
    return new RegExp(body, flags)
  } catch {
    return undefined
  }
}

/** Parses the pattern text. An invalid pattern comes back as a reason that never quotes the pattern. */
export function parseLeakPattern(text: string): LeakPattern | { reason: string } {
  let banned: RegExp | undefined
  let allowed: RegExp | undefined
  for (const [index, raw] of text.split('\n').entries()) {
    const line = raw.trim()
    if (line === '' || line.startsWith('#')) continue
    const colon = line.indexOf(':')
    const key = colon === -1 ? '' : line.slice(0, colon).trim()
    const body = line.slice(colon + 1).trim()
    if (key !== 'banned' && key !== 'docs-code-allowed')
      return { reason: `line ${index + 1} of the pattern is not "banned: <regex>" or "docs-code-allowed: <regex>"` }
    if (body === '') return { reason: `the ${key} line of the pattern is empty` }
    const regex = compile(body, key === 'banned' ? 'i' : 'gi')
    if (!regex) return { reason: `the ${key} line of the pattern is not a valid regular expression` }
    // A banned regex that matches empty text matches every line and every record.
    if (key === 'banned' && regex.test('')) return { reason: 'the banned line of the pattern matches empty text' }
    if (key === 'banned') banned = regex
    else allowed = regex
  }
  if (!banned) return { reason: 'the pattern has no "banned: <regex>" line' }
  return { banned, allowed }
}

/** Reads the pattern from GPU_ENGINE_LEAK_PATTERN or the pattern file. */
export function loadLeakPattern(env: Env = process.env): LoadedLeakPattern {
  const file = leakPatternFile(env)
  const text = env.GPU_ENGINE_LEAK_PATTERN || (existsSync(file) ? readFileSync(file, 'utf8') : undefined)
  if (text === undefined) return { status: 'missing', file }
  const parsed = parseLeakPattern(text)
  return 'reason' in parsed ? { status: 'invalid', reason: parsed.reason } : { status: 'ok', ...parsed }
}
