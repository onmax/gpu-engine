// FNV-1a hashing for feature rows and the definition hash. Pure TypeScript, no `crypto.subtle`. Owner: K1.

/** FNV-1a 32-bit over the UTF-8 bytes of `text`, starting from `basis`. */
export function fnv1a(_text: string, _basis: number): number {
  throw new Error('not implemented: K1')
}

/** Two FNV-1a 32-bit lanes over `bytes`, as 16 hex characters. */
export function hashBytes(_bytes: Uint8Array): string {
  throw new Error('not implemented: K1')
}
