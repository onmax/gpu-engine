import { describe, expect, it, vi } from 'vite-plus/test'
import { dense } from '../../src/layers/dense.ts'
import { createProgram } from '../../src/runtime/program.ts'
import { planOp, testRandom } from '../helpers/gradcheck.ts'
import { gpuRig } from '../helpers/gpu-rig.ts'

const rig = await gpuRig()
const pass = (label: string, code: string) => ({ label, code, dispatch: () => [1, 1, 1] as const })

describe.skipIf(!rig)('program', () => {
  it('rejects a WGSL compile error with the pass label', async () => {
    const passes = [{ label: 'broken pass', code: 'fn main( {', dispatch: () => [1, 1, 1] as const }]
    await expect(
      createProgram(rig!.device, {
        weights: new Float32Array(4),
        ops: [passes],
        inputLength: 4,
        scratchLength: 4,
        maxOutputLength: 4,
      }),
    ).rejects.toThrow(/broken pass/)
  })

  it('reports the first broken pass in plan order and leaves no error in the scope of the caller', async () => {
    const { device } = rig!
    const passes = [
      pass('good', '@compute @workgroup_size(1) fn main() {}'),
      pass('no entry point', '@compute @workgroup_size(1) fn other() {}'),
      pass('broken syntax', 'fn main( {'),
    ]
    device.pushErrorScope('validation')
    const program = createProgram(device, {
      weights: new Float32Array(4),
      ops: [passes],
      inputLength: 4,
      scratchLength: 4,
      maxOutputLength: 4,
    })
    const callerError = device.popErrorScope()
    await expect(program).rejects.toThrow(/^pipeline 'no entry point' failed validation: /)
    expect(await callerError).toBeNull()
    await expect(device.popErrorScope()).rejects.toThrow()
  })

  it('chains ops through the ping-pong buffers like the CPU chains forward passes', async () => {
    const random = testRandom(9)
    const maxTokens = 16
    const first = planOp({ kind: 'dense', size: 7, activation: 'tanh' }, 5)
    const second = planOp({ kind: 'dense', size: 6, activation: 'relu' }, 7, { offset: first.size })
    const third = planOp({ kind: 'dense', size: 3, activation: 'none' }, 6, { offset: second.size })
    const w = Float32Array.from({ length: third.size }, () => random() * 2 - 1)
    const n = 11
    const input = Float32Array.from({ length: maxTokens * 5 }, () => random() * 2 - 1)
    let cpu: Float32Array = input
    for (const { op } of [first, second, third]) cpu = dense.forward(op, w, cpu, n)

    const program = await createProgram(rig!.device, {
      weights: w,
      ops: [first, second, third].map(({ op }) => dense.wgsl(op, { maxTokens, maxWidth: 7 })),
      inputLength: input.length,
      scratchLength: maxTokens * 7,
      maxOutputLength: maxTokens * 3,
    })
    try {
      const gpu = await program.run(input, n, n * 3)
      expect(gpu.length).toBe(cpu.length)
      for (let k = 0; k < cpu.length; k++) expect(Math.abs((gpu[k] ?? 0) - (cpu[k] ?? 0))).toBeLessThanOrEqual(1e-5)
      // A second run on the same program reuses its buffers.
      const again = await program.run(input, 1, 3)
      expect([...again]).toEqual([...gpu.subarray(0, 3)])
    } finally {
      await program.destroy()
    }
  })

  it('maps only its own output and reads the bits a map of the whole buffer reads', async () => {
    const { device } = rig!
    const random = testRandom(5)
    const maxTokens = 512
    const { op, size } = planOp({ kind: 'dense', size: 3, activation: 'tanh' }, 5)
    const options = {
      weights: Float32Array.from({ length: size }, () => random() * 2 - 1),
      ops: [dense.wgsl(op, { maxTokens, maxWidth: 5 })],
      inputLength: maxTokens * 5,
      scratchLength: maxTokens * 5,
      maxOutputLength: maxTokens * 3,
    }
    const input = Float32Array.from({ length: options.inputLength }, () => random() * 2 - 1)
    const ranges: unknown[] = []
    let whole = false
    const createBuffer = device.createBuffer.bind(device)
    const spy = vi.spyOn(device, 'createBuffer').mockImplementation((descriptor) => {
      const buffer = createBuffer(descriptor)
      const mapAsync = buffer.mapAsync.bind(buffer)
      buffer.mapAsync = (mode, offset, length) => {
        if (whole) return mapAsync(mode)
        ranges.push([offset, length])
        return mapAsync(mode, offset, length)
      }
      return buffer
    })
    const program = await createProgram(device, options)
    try {
      const bits = async (n: number) => {
        const output = await program.run(input, n, n * 3)
        return [...new Uint32Array(output.buffer, output.byteOffset, output.length)]
      }
      // The longest run comes first, so the shorter ones reuse a buffer that holds its output.
      const lengths = [maxTokens, 1, maxTokens / 2, 0, maxTokens]
      for (const n of lengths) {
        whole = false
        const own = await bits(n)
        whole = true
        expect(own).toEqual(await bits(n))
        expect(own).toHaveLength(n * 3)
      }
      expect(ranges).toEqual(lengths.map((n) => [0, n * 12]))
    } finally {
      await program.destroy()
      spy.mockRestore()
    }
  })
})
