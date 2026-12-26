// The shipped entry: the promoted weights, the table, the runtime and the decode step. `npm run build` bundles it into
// dist/index.mjs, one module with no imports, that runs in browsers and in Node.
import { loadModel } from 'gpu-engine'
import type { BackendRequest, GpuDevice, GpuEntryPoint, Inspection, RunResult } from 'gpu-engine'
import type model from '../NEW_MODEL_NAME.model.ts'
import { decode } from './decode.ts'
import type { Result } from './decode.ts'
import { table } from './table.ts'
import { weightsHex } from './weights.ts'

export type { Result } from './decode.ts'

export interface LoadOptions {
  /** `auto` picks WebGPU or the CPU per run; `inspect()` says which and why. */
  readonly backend: BackendRequest
  /** A WebGPU entry point where `navigator.gpu` is missing, such as Node with the `webgpu` package. */
  readonly gpu?: GpuEntryPoint
  /** A device the app opened, to share it with the rest of the app; `destroy()` leaves it open. */
  readonly device?: GpuDevice
}

export interface Loaded {
  /** Never throws: `[error, undefined]` or `[undefined, result]`. */
  run(text: string): Promise<RunResult<Result>>
  inspect(): Inspection
  /** Frees the GPU buffers, and the device the model opened, once started runs finish; later runs return `RUN_MODEL_DESTROYED`. */
  destroy(): Promise<void>
}

function bytes(hex: string): Uint8Array {
  // Damaged hex reads as parseInt reads it, so loadModel reports the bytes it finds broken.
  if (/[^0-9a-f]/i.test(hex)) {
    return Uint8Array.from({ length: hex.length / 2 }, (_, index) =>
      Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16),
    )
  }
  const len = hex.length >>> 1
  const out = new Uint8Array(len)
  for (let i = 0; i < len; i++) {
    const hi = hex.charCodeAt(i << 1)
    const lo = hex.charCodeAt((i << 1) | 1)
    out[i] = ((hi <= 57 ? hi - 48 : (hi | 32) - 87) << 4) | (lo <= 57 ? lo - 48 : (lo | 32) - 87)
  }
  return out
}

/** Loads the promoted model and encodes the table once. Never rejects: a model that cannot load returns its error. */
export async function load(options: LoadOptions): Promise<Loaded> {
  const runtime = await loadModel<typeof model>(bytes(weightsHex), { ...options, table })
  return {
    async run(text) {
      const [error, ranking] = await runtime.run(text, { limit: 1 })
      return error === undefined ? [undefined, decode(ranking)] : [error, undefined]
    },
    inspect: () => runtime.inspect(),
    destroy: () => runtime.destroy(),
  }
}
