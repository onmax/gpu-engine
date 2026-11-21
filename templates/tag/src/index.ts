// The shipped entry: the promoted weights, the runtime and the decode step. `npm run build` bundles it into
// dist/index.mjs, one module with no imports, that runs in browsers and in Node.
import { loadModel } from 'gpu-engine'
import type { BackendRequest, Inspection, RunResult } from 'gpu-engine'
import type model from '../NEW_MODEL_NAME.model.ts'
import { decode } from './decode.ts'
import type { Result } from './decode.ts'
import { weightsBase64 } from './weights.ts'

export type { Result } from './decode.ts'

export interface LoadOptions {
  /** `auto` picks WebGPU or the CPU per run; `inspect()` says which and why. */
  readonly backend: BackendRequest
  /** A WebGPU entry point where `navigator.gpu` is missing, such as Node with the `webgpu` package. */
  readonly gpu?: GPU
}

export interface Loaded {
  /** Never throws: `[error, undefined]` or `[undefined, result]`. */
  run(text: string): Promise<RunResult<Result>>
  inspect(): Inspection
}

function bytes(base64: string): Uint8Array {
  return Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))
}

/** Loads the promoted model. Never rejects: a model that cannot load returns its error from every `run`. */
export async function load(options: LoadOptions): Promise<Loaded> {
  const runtime = await loadModel<typeof model>(bytes(weightsBase64), options)
  return {
    async run(text) {
      const [error, tags] = await runtime.run(text)
      return error === undefined ? [undefined, decode(tags, text)] : [error, undefined]
    },
    inspect: () => runtime.inspect(),
  }
}
