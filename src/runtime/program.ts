// WebGPU device helpers: one explicit bind group layout, a pipeline per pass, ping-pong activations, one command
// encoder per run and one readback. Adapted from gpu-utils (MIT), see THIRD_PARTY_NOTICES.md.
//
// Browser-safe: no `node:` imports and no WebGPU globals. Usage flags are the WebGPU constants inlined as numbers,
// so importing this module works where `GPUBufferUsage` does not exist.

import type { WgslPass } from '../kit/ops.ts'

const MAP_READ = 0x0001
const COPY_SRC = 0x0004
const COPY_DST = 0x0008
const UNIFORM = 0x0040
const STORAGE = 0x0080
const MAP_MODE_READ = 0x0001
const SHADER_STAGE_COMPUTE = 0x4

export interface ProgramOptions {
  /** All parameters, uploaded once: binding 0 of every pass. */
  readonly weights: Float32Array
  /**
   * The passes of each op, in order. Op 0 reads the input buffer; op `k` reads the output of op `k - 1`.
   * Outputs alternate between two scratch buffers.
   */
  readonly ops: readonly (readonly WgslPass[])[]
  /** Elements the input buffer holds: `maxTokens * slots` rows or `maxTokens * inWidth` floats. */
  readonly inputLength: number
  /** Floats each scratch buffer and the temp buffer hold: `maxTokens * maxWidth`. */
  readonly scratchLength: number
}

export interface Program {
  /**
   * Uploads the input and the token count, runs every pass in one command encoder and reads back the first
   * `outputLength` floats of the last op's output. Rejects on a validation error, and after `destroy`. Runs share
   * the input, params and scratch buffers, so they go one at a time, in call order.
   */
  run(input: Int32Array | Float32Array, n: number, outputLength: number): Promise<Float32Array>
  /** Frees the buffers once the runs already called have finished. The device stays usable. */
  destroy(): Promise<void>
}

/** Storage buffers must be non-empty and a multiple of 4 bytes; 16 also covers the uniform. */
function byteSize(elements: number): number {
  return Math.max(16, Math.ceil((elements * 4) / 16) * 16)
}

async function compile(device: GPUDevice, layout: GPUPipelineLayout, pass: WgslPass): Promise<GPUComputePipeline> {
  device.pushErrorScope('validation')
  const module = device.createShaderModule({ label: pass.label, code: pass.code })
  const info = await module.getCompilationInfo()
  const errors = info.messages.filter((message) => message.type === 'error')
  if (errors.length > 0) {
    await device.popErrorScope()
    const text = errors.map((message) => `${message.lineNum}:${message.linePos} ${message.message}`).join('; ')
    throw new Error(`WGSL compile failed in '${pass.label}': ${text}`)
  }
  const pipeline = device.createComputePipeline({ label: pass.label, layout, compute: { module, entryPoint: 'main' } })
  const error = await device.popErrorScope()
  if (error) throw new Error(`pipeline '${pass.label}' failed validation: ${error.message}`)
  return pipeline
}

/** Compiles every pass against the fixed bindings of src/kit/ops.ts. Rejects with the pass label on a WGSL error. */
export async function createProgram(device: GPUDevice, options: ProgramOptions): Promise<Program> {
  const { weights, ops, inputLength, scratchLength } = options
  if (ops.length === 0) throw new Error('a program needs at least one op')

  const bindingTypes: readonly GPUBufferBindingType[] = [
    'read-only-storage',
    'uniform',
    'read-only-storage',
    'storage',
    'storage',
  ]
  const bindGroupLayout = device.createBindGroupLayout({
    label: 'gpu-engine bindings',
    entries: bindingTypes.map((type, binding) => ({ binding, visibility: SHADER_STAGE_COMPUTE, buffer: { type } })),
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] })

  const buffer = (label: string, elements: number, usage: number) =>
    device.createBuffer({ label, size: byteSize(elements), usage })
  const weightBuffer = buffer('weights', weights.length, STORAGE | COPY_DST)
  const params = buffer('params', 4, UNIFORM | COPY_DST)
  const input = buffer('input', inputLength, STORAGE | COPY_DST)
  const scratchA = buffer('scratch a', scratchLength, STORAGE | COPY_SRC)
  const scratchB = buffer('scratch b', scratchLength, STORAGE | COPY_SRC)
  const temp = buffer('temp', scratchLength, STORAGE)
  const all = [weightBuffer, params, input, scratchA, scratchB, temp]
  const free = () => {
    for (const item of all) item.destroy()
  }
  if (weights.length > 0)
    device.queue.writeBuffer(weightBuffer, 0, weights.buffer, weights.byteOffset, weights.byteLength)

  // Op k writes scratch a when k is even and scratch b when odd, and reads what op k - 1 wrote (op 0 reads input).
  const outputOf = (k: number) => (k % 2 === 0 ? scratchA : scratchB)
  const steps: { readonly pass: WgslPass; readonly pipeline: GPUComputePipeline; readonly bindGroup: GPUBindGroup }[] =
    []
  try {
    for (const [k, passes] of ops.entries()) {
      const bindGroup = device.createBindGroup({
        label: `op ${k}`,
        layout: bindGroupLayout,
        entries: [weightBuffer, params, k === 0 ? input : outputOf(k - 1), outputOf(k), temp].map((item, binding) => ({
          binding,
          resource: { buffer: item },
        })),
      })
      for (const pass of passes) steps.push({ pass, pipeline: await compile(device, layout, pass), bindGroup })
    }
  } catch (error) {
    free()
    throw error
  }
  const output = outputOf(ops.length - 1)

  async function runOnce(data: Int32Array | Float32Array, n: number, outputLength: number): Promise<Float32Array> {
    if (data.length > inputLength) throw new Error(`input has ${data.length} elements, the buffer holds ${inputLength}`)
    if (outputLength > scratchLength) {
      throw new Error(`output of ${outputLength} floats exceeds the scratch buffer of ${scratchLength}`)
    }
    device.pushErrorScope('validation')
    device.queue.writeBuffer(params, 0, new Uint32Array([n]))
    if (data.length > 0) device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
    const staging = buffer('readback', outputLength, MAP_READ | COPY_DST)
    // The readback buffer is freed however the run ends: a validation error, a failed map or a throw while encoding.
    try {
      const encoder = device.createCommandEncoder()
      const compute = encoder.beginComputePass()
      for (const step of steps) {
        const [x, y, z] = step.pass.dispatch(n)
        if (x * y * z === 0) continue
        compute.setPipeline(step.pipeline)
        compute.setBindGroup(0, step.bindGroup)
        compute.dispatchWorkgroups(x, y, z)
      }
      compute.end()
      if (outputLength > 0) encoder.copyBufferToBuffer(output, 0, staging, 0, outputLength * 4)
      device.queue.submit([encoder.finish()])
      const error = await device.popErrorScope()
      if (error) throw new Error(`run failed validation: ${error.message}`)
      await staging.mapAsync(MAP_MODE_READ)
      const result = new Float32Array(staging.getMappedRange().slice(0, outputLength * 4))
      staging.unmap()
      return result
    } finally {
      staging.destroy()
    }
  }

  // Each run starts when the previous one has settled; `destroy` frees the buffers after the last run called.
  let queue: Promise<unknown> = Promise.resolve()
  let destroyed: Promise<void> | undefined
  return {
    run(data, n, outputLength) {
      if (destroyed !== undefined) return Promise.reject(new Error('the program was destroyed'))
      const result = queue.then(() => runOnce(data, n, outputLength))
      queue = result.catch(() => undefined)
      return result
    },
    destroy() {
      destroyed ??= queue.then(() => free())
      return destroyed
    },
  }
}
