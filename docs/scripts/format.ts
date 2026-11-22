// The number rule for parameter counts, stars and weight sizes. The list repository (scripts/format.ts) and the
// gpu-engine docs site (docs/scripts/format.ts) hold the same file, and the same test/format.test.ts, so the list
// README and the site's Ecosystem page print the same numbers. Change both copies together.

const trim = (value: number) => value.toFixed(1).replace(/\.0$/, '')

/** 950 as `950`, 12_480 as `12.5K`, 154_000 as `154K`, 1_000_000 as `1M`. */
export function formatCount(n: number): string {
  if (n < 1000) return String(n)
  if (n < 100_000) return `${trim(n / 1000)}K`
  const thousands = Math.round(n / 1000)
  if (thousands < 1000) return `${thousands}K`
  return `${trim(n / 1_000_000)}M`
}

/** 1 kB = 1000 bytes: 49_180 as `49.2 kB`, 239_000 as `239 kB`. */
export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`
  if (bytes < 100_000) return `${trim(bytes / 1000)} kB`
  const kilobytes = Math.round(bytes / 1000)
  if (kilobytes < 1000) return `${kilobytes} kB`
  return `${trim(bytes / 1_000_000)} MB`
}
