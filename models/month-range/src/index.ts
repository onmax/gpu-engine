// The shipped entry: the promoted weights, the runtime and the decode step. `npm run build` bundles it into
// dist/index.mjs, one module with no imports, that runs in browsers and in Node.
import { loadModel } from 'gpu-engine'
import type { BackendRequest, GpuDevice, GpuEntryPoint, Inspection, RunResult } from 'gpu-engine'
import type model from '../month-range.model.ts'
import { decode, headOf } from './decode.ts'
import type { Result } from './decode.ts'
import { correct } from './spell.ts'
import { weightsHex } from './weights.ts'

export type { Anchor, Calendar, Part, Result } from './decode.ts'
export { resolve } from './resolve.ts'
export type { MonthRange, YearMonth } from './resolve.ts'

export interface LoadOptions {
  /** `auto` picks WebGPU or the CPU per run; `inspect()` says which and why. */
  readonly backend: BackendRequest
  /** A WebGPU entry point where `navigator.gpu` is missing, such as Node with the `webgpu` package. */
  readonly gpu?: GpuEntryPoint
  /** A WebGPU device the app already holds; `destroy()` frees buffers without destroying it. */
  readonly device?: GpuDevice
}

export interface Loaded {
  /** Never throws: `[error, undefined]` or `[undefined, result]`. */
  run(text: string): Promise<RunResult<Result>>
  inspect(): Inspection
  /** Frees the GPU buffers and device once started runs finish; later runs return `RUN_MODEL_DESTROYED`. */
  destroy(): Promise<void>
}

function bytes(hex: string): Uint8Array {
  const len = hex.length >>> 1
  const out = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    const hi = hex.charCodeAt(i << 1)
    const lo = hex.charCodeAt((i << 1) | 1)
    out[i] = ((hi <= 57 ? hi - 48 : (hi | 32) - 87) << 4) | (lo <= 57 ? lo - 48 : (lo | 32) - 87)
  }
  return out
}

/** Loads the promoted model. Never rejects: a model that cannot load returns its error from every `run`. */
export async function load(options: LoadOptions): Promise<Loaded> {
  const runtime = await loadModel<typeof model>(bytes(weightsHex), options)
  return {
    async run(text) {
      const head = headOf(text)
      const repaired = correct(head)
      const [error, tags] = await runtime.run(repaired)
      return error === undefined
        ? [undefined, decode(tags, repaired, head === text ? undefined : text, head.length)]
        : [error, undefined]
    },
    inspect: () => runtime.inspect(),
    destroy: () => runtime.destroy(),
  }
}
