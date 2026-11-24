// An SVG opened directly is a document on gpu-engine.dev. Accept only passive SVG markup and raster images.

export const minIconBytes = 64
export const maxIconBytes = 256 * 1024
const maxSvgBytes = 64 * 1024

const elements = new Set('svg g path rect circle ellipse line polyline polygon text title desc style'.split(' '))
const attributes = new Set(
  (
    'class id viewBox preserveAspectRatio width height x y x1 x2 y1 y2 cx cy r rx ry d points ' +
    'fill fill-rule fill-opacity stroke stroke-width stroke-linecap stroke-linejoin stroke-miterlimit ' +
    'stroke-dasharray stroke-dashoffset stroke-opacity opacity transform text-anchor font-family font-size font-weight'
  ).split(' '),
)
const declaration = /^<\?xml version="1\.0"(?: encoding="UTF-8")?\?>/
const tag = /^<(\/?)([a-zA-Z]+)([^<>]*?)(\/?)>$/
const attribute = /[ \t\r\n]+([a-zA-Z][\w-]*)[ \t\r\n]*=[ \t\r\n]*(?:"([^"<&]*)"|'([^'<&]*)')/gy
const colorRule = /\.[a-zA-Z][\w-]*\s*\{\s*(?:(?:fill|stroke)\s*:\s*#[\da-fA-F]{3,8}\s*;\s*)+\}/.source
const stylesheet = new RegExp(
  `^(?:\\s*(?:${colorRule}|@media \\(prefers-color-scheme: (?:dark|light)\\)\\s*\\{(?:\\s*${colorRule})+\\s*\\}))*\\s*$`,
)
const whitespace = /^[ \t\r\n]*$/

function safeAttributes(attrs: string, root: boolean): boolean {
  const seen = new Set<string>()
  let end = 0
  for (const [matched, key, doubleQuoted, singleQuoted] of attrs.matchAll(attribute)) {
    if (!key || seen.has(key)) return false
    seen.add(key)
    const content = doubleQuoted ?? singleQuoted ?? ''
    if (key === 'xmlns') {
      if (!root || content !== 'http://www.w3.org/2000/svg') return false
    } else {
      const allowedValue = key === 'transform' ? /^[\w.,%() +\t\r\n-]*$/ : /^[\w.,%# +\t\r\n-]*$/
      if (!attributes.has(key) || !allowedValue.test(content)) return false
    }
    end += matched.length
  }
  return (!root || seen.has('xmlns')) && whitespace.test(attrs.slice(end))
}

/** Accept a small XML subset with passive elements, attributes and local color rules. */
export function isSafeSvg(text: string): boolean {
  const body = text.replace(declaration, '')
  const stack: string[] = []
  let root = false
  let end = 0
  for (const token of body.matchAll(/<!--(?:(?!--)[\s\S])*-->|<[^<>]*>|[^<>&]+/g)) {
    if (token.index !== end) return false
    const value = token[0]
    end += value.length
    const parent = stack.at(-1)
    if (value.startsWith('<!--')) {
      if (parent === 'style' || !/^<!--(?:(?!--)[\s\S])*-->$/.test(value)) return false
      continue
    }
    if (!value.startsWith('<')) {
      if (parent === 'style') {
        if (!stylesheet.test(value)) return false
      } else if (parent !== 'text' && parent !== 'title' && parent !== 'desc' && !whitespace.test(value)) {
        return false
      }
      continue
    }
    const parts = tag.exec(value)
    if (!parts) return false
    const [, closing, name, attrs = '', selfClosing] = parts
    if (!name || !elements.has(name)) return false
    if (closing) {
      if (!whitespace.test(attrs) || selfClosing || stack.pop() !== name) return false
      continue
    }
    if (!parent) {
      if (root || name !== 'svg') return false
      root = true
    } else if (parent !== 'svg' && parent !== 'g') return false
    if (!safeAttributes(attrs, !parent)) return false
    if (!selfClosing) stack.push(name)
  }
  return root && end === body.length && stack.length === 0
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
