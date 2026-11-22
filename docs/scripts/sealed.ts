import { readdirSync } from 'node:fs'
import { join } from 'node:path'

/** Every path under `dir` that is, or sits inside, a `data/test/` folder, relative to `dir` with `/` separators. */
export function sealedPaths(dir: string): string[] {
  const found: string[] = []
  const walk = (path: string) => {
    for (const entry of readdirSync(join(dir, path), { withFileTypes: true })) {
      if (entry.name === 'node_modules') continue
      const child = path ? `${path}/${entry.name}` : entry.name
      if (/(?:^|\/)data\/test(?:\/|$)/.test(child)) found.push(child)
      if (entry.isDirectory()) walk(child)
    }
  }
  walk('')
  return found
}
