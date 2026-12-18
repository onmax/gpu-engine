// The home page hero's tabs whose copy button is counted (SPEC section 12, Docs site). The route takes nothing else.
export const COPY_TARGETS = ['agents', 'humans'] as const

export type CopyTarget = (typeof COPY_TARGETS)[number]

export function isCopyTarget(value: unknown): value is CopyTarget {
  return COPY_TARGETS.some((target) => target === value)
}
