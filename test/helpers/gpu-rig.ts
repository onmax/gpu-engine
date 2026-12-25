// Runs one op's WGSL passes on a Dawn device (the `webgpu` package) and reads the output back.
// `gpuRig()` fails when GPU_ENGINE_GPU=1 and no adapter exists, and resolves to undefined otherwise, so a test
// file can skip. Opening the device follows gpu-icons-search (MIT), see THIRD_PARTY_NOTICES.md.

import type { ForwardOp, OpInput } from '../../src/kit/ops.ts'
import { createProgram } from '../../src/runtime/program.ts'
import type { OpPlan, OpSpec } from '../../src/types.ts'

export interface GpuRig {
  /** Vendor, architecture and description of the adapter, for example `mesa llvmpipe`. */
  readonly adapter: string
  readonly device: GPUDevice
  /**
   * Runs the op's passes on `n` tokens of `input` with all parameters `w`, as the model pipeline will: shapes
   * inlined for `maxTokens`, buffers sized for `maxTokens`, only `n` in the uniform. Returns `n * op.outWidth`.
   */
  run<S extends OpSpec>(
    forward: ForwardOp<S>,
    op: OpPlan<S>,
    w: Float32Array,
    input: OpInput,
    n: number,
    maxTokens: number,
  ): Promise<Float32Array>
}

// The Dawn instance must stay referenced while a device is in use: if it is collected, the process crashes.
let instance: GPU | undefined
let rig: Promise<GpuRig | undefined> | undefined

async function open(): Promise<GpuRig | undefined> {
  const required = process.env.GPU_ENGINE_GPU === '1'
  let adapter: GPUAdapter | null = null
  let reason = 'no adapter'
  try {
    const { create } = await import('webgpu')
    instance ??= create([])
    adapter = await instance.requestAdapter()
  } catch (error) {
    reason = error instanceof Error ? error.message : String(error)
  }
  if (!adapter) {
    if (required) {
      throw new Error(
        `GPU_ENGINE_GPU=1 but WebGPU found ${reason}. On Linux without a GPU install Mesa lavapipe: sudo apt-get install mesa-vulkan-drivers`,
      )
    }
    return undefined
  }
  const { vendor, architecture, description } = adapter.info
  const device = await adapter.requestDevice()
  return {
    adapter: [vendor, architecture, description].filter(Boolean).join(' '),
    device,
    async run(forward, op, w, input, n, maxTokens) {
      const maxWidth = Math.max(op.inWidth, op.outWidth)
      const passes = forward.wgsl(op, { maxTokens, maxWidth })
      const inputLength = Math.max(input.length, maxTokens * op.inWidth)
      const program = await createProgram(device, {
        weights: w,
        ops: [passes],
        inputLength,
        scratchLength: maxTokens * maxWidth,
        maxOutputLength: maxTokens * op.outWidth,
      })
      try {
        return await program.run(input, n, n * op.outWidth)
      } finally {
        await program.destroy()
      }
    },
  }
}

/** The shared rig for this process. */
export function gpuRig(): Promise<GpuRig | undefined> {
  rig ??= open()
  return rig
}
