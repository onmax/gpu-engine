// FNV-1a hashing for feature rows and the definition hash. Pure TypeScript, no `crypto.subtle`. Owner: K1.

const PRIME = 0x01000193
const STEP = 0x9e3779b9

/** The standard FNV-1a 32-bit offset basis, lane 0. */
export const FNV_BASIS = 0x811c9dc5
const FNV_BASIS_1 = (FNV_BASIS + STEP) >>> 0

/** Offset basis of lane `lane`: `FNV_BASIS + lane * 0x9e3779b9`, modulo 2^32. */
export function fnvBasis(lane: number): number {
  return (FNV_BASIS + Math.imul(lane, STEP)) >>> 0
}

/** FNV-1a 32-bit over `bytes`, starting from `basis`. */
export function fnv1aBytes(bytes: Uint8Array, basis: number): number {
  let hash = basis >>> 0
  for (let i = 0; i < bytes.length; i++) hash = Math.imul(hash ^ bytes[i]!, PRIME)
  return hash >>> 0
}

/** FNV-1a 32-bit over the lowercased ASCII bytes of `text`, starting from `basis`. */
export function fnv1aAsciiLower(text: string, basis: number): number {
  return fnv1aAsciiLowerRange(text, 0, text.length, basis)
}

/** FNV-1a 32-bit over the lowercased ASCII bytes of `text[start..end)`, starting from `basis`. */
export function fnv1aAsciiLowerRange(text: string, start: number, end: number, basis: number): number {
  let hash = basis >>> 0
  for (let i = start; i < end; i++) {
    let code = text.charCodeAt(i)
    if (code >= 65 && code <= 90) code += 32
    hash = Math.imul(hash ^ code, PRIME)
  }
  return hash >>> 0
}

function fnvCodePoint(hash: number, cp: number): number {
  if (cp < 0x80) return Math.imul(hash ^ cp, PRIME)
  if (cp < 0x800) return Math.imul(Math.imul(hash ^ (0xc0 | (cp >> 6)), PRIME) ^ (0x80 | (cp & 0x3f)), PRIME)
  if (cp < 0x10000) {
    return Math.imul(
      Math.imul(Math.imul(hash ^ (0xe0 | (cp >> 12)), PRIME) ^ (0x80 | ((cp >> 6) & 0x3f)), PRIME) ^
        (0x80 | (cp & 0x3f)),
      PRIME,
    )
  }
  return Math.imul(
    Math.imul(
      Math.imul(Math.imul(hash ^ (0xf0 | (cp >> 18)), PRIME) ^ (0x80 | ((cp >> 12) & 0x3f)), PRIME) ^
        (0x80 | ((cp >> 6) & 0x3f)),
      PRIME,
    ) ^
      (0x80 | (cp & 0x3f)),
    PRIME,
  )
}

/**
 * FNV-1a 32-bit over the UTF-8 bytes of `text` without allocating a `Uint8Array`.
 * Replaces lone surrogates with U+FFFD (0xef, 0xbf, 0xbd), matching `TextEncoder`.
 */
export function fnv1aUtf8String(text: string, basis: number): number {
  let hash = basis >>> 0
  const len = text.length
  for (let i = 0; i < len; i++) {
    let cp = text.charCodeAt(i)
    if (cp >= 0xd800 && cp <= 0xdfff) {
      const low = cp <= 0xdbff && i + 1 < len ? text.charCodeAt(i + 1) : 0
      if (low >= 0xdc00 && low <= 0xdfff) {
        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00)
        i++
      } else {
        cp = 0xfffd
      }
    }
    hash = fnvCodePoint(hash, cp)
  }
  return hash >>> 0
}

/**
 * Lowercased code point for scripts where `toLowerCase().normalize('NFC')` is 1-to-1 and NFC-closed:
 * ASCII, Latin-1 Supplement, Basic Cyrillic, Hebrew, Arabic, and settled CJK. Returns -1 otherwise.
 */
function settledLower(code: number): number {
  if (code < 0x80) return code >= 65 && code <= 90 ? code + 32 : code
  if (code <= 0xff) return code >= 0xc0 && code <= 0xde && code !== 0xd7 ? code + 32 : code
  if (code >= 0x410 && code <= 0x44f) return code <= 0x42f ? code + 32 : code
  if (
    (code >= 0x5d0 && code <= 0x5ea) ||
    (code >= 0x621 && code <= 0x64a) ||
    (code >= 0x3041 && code <= 0x3096) ||
    (code >= 0x30a1 && code <= 0x30fe) ||
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0xac00 && code <= 0xd7a3)
  ) {
    return code
  }
  return -1
}

/**
 * Direct UTF-8 FNV-1a over `text[start..end)` for NFC-closed, 1-to-1 lowercase scripts.
 * Returns -1 if any code unit needs `toLowerCase().normalize('NFC')`.
 */
export function tryFastHashRange(text: string, start: number, end: number, basis: number): number {
  let hash = basis >>> 0
  for (let i = start; i < end; i++) {
    const cp = settledLower(text.charCodeAt(i))
    if (cp < 0) return -1
    hash = fnvCodePoint(hash, cp)
  }
  return hash >>> 0
}

export function writeTwoBuckets(
  rows: Int32Array,
  at: number,
  base: number,
  buckets: number,
  h0: number,
  h1: number,
): void {
  const r0 = (h0 >>> 0) % buckets
  let r1 = (h1 >>> 0) % buckets
  if (r1 === r0) r1 = (r1 + 1) % buckets
  rows[at] = base + r0
  rows[at + 1] = base + r1
}

/** Single-pass 2-lane FNV-1a over lowercased ASCII `text[start..end)` into `rows[at..at+1]`. */
export function writeHashTwoAscii(
  rows: Int32Array,
  at: number,
  base: number,
  buckets: number,
  text: string,
  start: number,
  end: number,
): void {
  let h0 = FNV_BASIS
  let h1 = FNV_BASIS_1
  for (let i = start; i < end; i++) {
    let code = text.charCodeAt(i)
    if (code >= 65 && code <= 90) code += 32
    h0 = Math.imul(h0 ^ code, PRIME)
    h1 = Math.imul(h1 ^ code, PRIME)
  }
  writeTwoBuckets(rows, at, base, buckets, h0, h1)
}

/** Single-pass 2-lane FNV-1a over NFC-closed, 1-to-1 lowercase scripts in `text[start..end)`. */
export function tryWriteHashTwoRange(
  rows: Int32Array,
  at: number,
  base: number,
  buckets: number,
  text: string,
  start: number,
  end: number,
): boolean {
  let h0 = FNV_BASIS
  let h1 = FNV_BASIS_1
  for (let i = start; i < end; i++) {
    const cp = settledLower(text.charCodeAt(i))
    if (cp < 0) return false
    if (cp < 0x80) {
      h0 = Math.imul(h0 ^ cp, PRIME)
      h1 = Math.imul(h1 ^ cp, PRIME)
    } else if (cp < 0x800) {
      const b0 = 0xc0 | (cp >> 6)
      const b1 = 0x80 | (cp & 0x3f)
      h0 = Math.imul(Math.imul(h0 ^ b0, PRIME) ^ b1, PRIME)
      h1 = Math.imul(Math.imul(h1 ^ b0, PRIME) ^ b1, PRIME)
    } else {
      const b0 = 0xe0 | (cp >> 12)
      const b1 = 0x80 | ((cp >> 6) & 0x3f)
      const b2 = 0x80 | (cp & 0x3f)
      h0 = Math.imul(Math.imul(Math.imul(h0 ^ b0, PRIME) ^ b1, PRIME) ^ b2, PRIME)
      h1 = Math.imul(Math.imul(Math.imul(h1 ^ b0, PRIME) ^ b1, PRIME) ^ b2, PRIME)
    }
  }
  writeTwoBuckets(rows, at, base, buckets, h0, h1)
  return true
}

/** Two FNV-1a 32-bit lanes over `bytes`, as 16 hex characters. */
export function hashBytes(bytes: Uint8Array): string {
  const hex = (lane: number) => fnv1aBytes(bytes, fnvBasis(lane)).toString(16).padStart(8, '0')
  return hex(0) + hex(1)
}
