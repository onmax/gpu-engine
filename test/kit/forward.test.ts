import { describe, expect, it } from 'vite-plus/test'
import { createForwardScratch, forward, type OpRegistry } from '../../src/kit/forward.ts'
import type { ForwardOp, HeadForwardOp, OpCache } from '../../src/kit/ops.ts'
import { plan } from '../../src/kit/plan.ts'
import type { CanonicalDefinition, Layer, OpPlan } from '../../src/types.ts'

// Fake ops: each output value records the op and reads its input, so the walk order and widths are visible.
function fakeLayer(kind: string, calls: string[]): ForwardOp<Layer> {
  return {
    forward(op: OpPlan, w, x, n, cache?: OpCache) {
      calls.push(
        `${kind}:${op.index}:${op.inWidth}->${op.outWidth}:n=${n}:${x instanceof Int32Array ? 'rows' : 'floats'}`,
      )
      const [first] = op.tensors
      const out = new Float32Array(n * op.outWidth)
      for (let t = 0; t < n; t++) {
        for (let o = 0; o < op.outWidth; o++)
          out[t * op.outWidth + o] = (x[t * op.inWidth] ?? 0) + (w[first?.offset ?? 0] ?? 0)
      }
      cache?.set('x', x)
      return out
    },
    wgsl: () => [],
  }
}

function fakeHead(calls: string[], perInput: boolean): HeadForwardOp {
  return {
    forward(op: OpPlan, _w, x, n) {
      calls.push(`${op.spec.kind}:${op.index}:${op.inWidth}->${op.outWidth}:n=${n}`)
      return Float32Array.from({ length: perInput ? op.outWidth : n * op.outWidth }, (_, k) => (x[k] ?? 0) + 100)
    },
    wgsl: () => [],
    decode: () => [],
  }
}

function registry(calls: string[], perInputHead = false): OpRegistry {
  return {
    layers: {
      embed: fakeLayer('embed', calls),
      conv: fakeLayer('conv', calls),
      biScan: fakeLayer('biScan', calls),
      dense: fakeLayer('dense', calls),
    },
    heads: {
      tag: fakeHead(calls, false),
      pooled: fakeHead(calls, perInputHead),
      retrieve: fakeHead(calls, perInputHead),
    },
  }
}

const definition = {
  name: 'walk',
  input: {
    kind: 'tokens',
    max: 4,
    rows: [
      { kind: 'flag', name: 'a' },
      { kind: 'flag', name: 'b' },
    ],
  },
  net: [
    { kind: 'embed', size: 3 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 2 },
    { kind: 'dense', size: 5, activation: 'none' },
  ],
  head: { kind: 'tag', labels: ['x', 'y'] },
} as const satisfies CanonicalDefinition

describe('forward', () => {
  it('walks the ops in plan order, feeding each output to the next op', () => {
    const calls: string[] = []
    const modelPlan = plan(definition)
    const weights = new Float32Array(modelPlan.size).fill(1)
    const rows = Int32Array.from([0, 1, 1, -1, -1, 0])
    const logits = forward(modelPlan, weights, rows, 3, undefined, registry(calls))
    expect(calls).toEqual([
      'embed:0:2->3:n=3:rows',
      'conv:1:3->3:n=3:floats',
      'biScan:2:3->4:n=3:floats',
      'dense:3:4->5:n=3:floats',
      'tag:4:5->2:n=3',
    ])
    // Each layer writes its first input value plus 1 to every output: tokens read rows 0, 1, -1, so dense outputs
    // 4, 5 and 3 on every channel. The fake head adds 100 to the first n * 2 dense outputs.
    expect([...logits]).toEqual([104, 104, 104, 104, 104, 105])
  })

  it('fills one cache per op when given', () => {
    const modelPlan = plan(definition)
    const caches: OpCache[] = []
    forward(modelPlan, new Float32Array(modelPlan.size), new Int32Array(8), 4, caches, registry([]))
    expect(caches).toHaveLength(4 + 1)
    expect(caches[0]?.get('x')).toBeInstanceOf(Int32Array)
    expect(caches[1]?.get('x')).toBeInstanceOf(Float32Array)
  })

  it('returns one row of logits per input for a pooled head', () => {
    const modelPlan = plan({ ...definition, head: { kind: 'pooled', labels: ['p', 'q', 'r'] } })
    const logits = forward(
      modelPlan,
      new Float32Array(modelPlan.size),
      new Int32Array(6),
      3,
      undefined,
      registry([], true),
    )
    expect(logits).toHaveLength(3)
  })

  it('sizes the scratch of a pooled head for one row, not one per token', () => {
    const labels = Array.from({ length: 100 }, (_, index) => `l${index}`)
    const modelPlan = plan({ ...definition, head: { kind: 'pooled', labels } })
    const widest = Math.max(...modelPlan.ops.slice(0, -1).map((op) => op.outWidth))
    expect(createForwardScratch(modelPlan).outputs[0]).toHaveLength(Math.max(modelPlan.maxTokens * widest, 100))
  })

  it('runs zero tokens', () => {
    const calls: string[] = []
    const modelPlan = plan(definition)
    expect(
      forward(modelPlan, new Float32Array(modelPlan.size), new Int32Array(0), 0, undefined, registry(calls)),
    ).toHaveLength(0)
    expect(calls).toHaveLength(5)
  })

  it('rejects weights, token counts and rows that do not fit the plan', () => {
    const modelPlan = plan(definition)
    const weights = new Float32Array(modelPlan.size)
    const ops = registry([])
    expect(() => forward(modelPlan, new Float32Array(1), new Int32Array(2), 1, undefined, ops)).toThrow('weights')
    expect(() => forward(modelPlan, weights, new Int32Array(10), 5, undefined, ops)).toThrow('n is 5')
    expect(() => forward(modelPlan, weights, new Int32Array(3), 2, undefined, ops)).toThrow('expected 4 feature rows')
  })

  it('rejects an op that returns the wrong number of values', () => {
    const modelPlan = plan(definition)
    const ops = registry([])
    const broken: OpRegistry = {
      ...ops,
      layers: { ...ops.layers, conv: { forward: () => new Float32Array(1), wgsl: () => [] } },
    }
    expect(() => forward(modelPlan, new Float32Array(modelPlan.size), new Int32Array(4), 2, undefined, broken)).toThrow(
      'op 1 (conv) returned 1 values, expected 6',
    )
  })
})
