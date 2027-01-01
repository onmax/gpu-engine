// How parity and the reports name a software adapter. The runtime only asks whether an adapter is one
// (`src/runtime/adapter.ts`), so shipped models carry no names.

import { isSoftware } from '../runtime/adapter.ts'

/** Software rasterizers by name, looked up in this order, so `mesa software llvmpipe` is named `llvmpipe`. */
const softwareNames = ['llvmpipe', 'lavapipe', 'swiftshader', 'softpipe', 'warp']

/**
 * `software adapter (llvmpipe)` for a known software rasterizer, `software adapter` for another adapter whose name
 * says software, and undefined for any other adapter, which parity counts as a real GPU.
 */
export function softwareAdapter(adapter: string): string | undefined {
  if (!isSoftware(adapter)) return undefined
  const name = softwareNames.find((candidate) => new RegExp(`\\b${candidate}\\b`, 'iu').test(adapter))
  return name === undefined ? 'software adapter' : `software adapter (${name})`
}
