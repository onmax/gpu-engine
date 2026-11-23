// The image check for Ecosystem logos, a copy of scripts/icon-files.ts in the list repository, which applies it when it
// fetches them. The site checks again before it serves a file from public/ecosystem/: an SVG served from gpu-engine.dev
// runs any script it holds when opened directly, so only a shapes-only SVG and raster images pass.

export const minIconBytes = 64
export const maxIconBytes = 256 * 1024
const maxSvgBytes = 64 * 1024

/** An SVG that draws only shapes: no script, event handler, embedded document, entity, link or outside resource. */
export function isSafeSvg(text: string): boolean {
  if (!/^\s*(?:<\?xml[^>]*\?>\s*)?(?:<!--[\s\S]*?-->\s*)*<svg[\s>]/i.test(text)) return false
  if (/<(?:script|foreignObject|iframe|embed|object|a|image|use|animate|set|handler|listener)[\s>/]/i.test(text))
    return false
  if (/<!(?:ENTITY|DOCTYPE)|javascript:|@import/i.test(text)) return false
  if (/\son[a-z]+\s*=/i.test(text)) return false
  if (/(?:^|[\s:])href\s*=\s*["']?(?!#)/i.test(text)) return false
  if (/url\(\s*["']?(?!#)/i.test(text)) return false
  return true
}

/** The image type from the file's bytes, or null when the site does not serve it. */
export function sniff(bytes: Uint8Array): 'png' | 'ico' | 'jpg' | 'gif' | 'webp' | 'svg' | null {
  if (bytes.length < minIconBytes || bytes.length > maxIconBytes) return null
  const starts = (...head: number[]) => head.every((byte, index) => bytes[index] === byte)
  if (starts(0x89, 0x50, 0x4e, 0x47)) return 'png'
  if (starts(0x00, 0x00, 0x01, 0x00)) return 'ico'
  if (starts(0xff, 0xd8, 0xff)) return 'jpg'
  if (starts(0x47, 0x49, 0x46, 0x38)) return 'gif'
  if (starts(0x52, 0x49, 0x46, 0x46) && String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP') return 'webp'
  if (bytes.length > maxSvgBytes) return null
  let text: string
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return null
  }
  return isSafeSvg(text) ? 'svg' : null
}

/** The file's text when it is an SVG, the one icon type `pnpm leak` reads as text. */
export const svgText = (bytes: Uint8Array) => (sniff(bytes) === 'svg' ? new TextDecoder().decode(bytes) : null)
