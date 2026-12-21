// FNV-1a hashing for feature rows and the definition hash. Pure TypeScript, no `crypto.subtle`. Owner: K1.

const PRIME = 0x01000193
const STEP = 0x9e3779b9

/** The standard FNV-1a 32-bit offset basis, lane 0. */
export const FNV_BASIS = 0x811c9dc5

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

/** Two FNV-1a 32-bit lanes over `bytes`, as 16 hex characters. */
export function hashBytes(bytes: Uint8Array): string {
  const hex = (lane: number) => fnv1aBytes(bytes, fnvBasis(lane)).toString(16).padStart(8, '0')
  return hex(0) + hex(1)
}
