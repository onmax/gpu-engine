import { describe, expect, it } from 'vite-plus/test'
import { hashBytes } from '../../src/kit/hash.ts'
import { budgetFloorBytes, definitionHash, definitionJson, plan } from '../../src/kit/plan.ts'
import type { CanonicalDefinition, Head, ModelDefinition } from '../../src/types.ts'

// Three flag rows: 3 slots and 3 embedding rows, so every count below is a hand calculation.
const small = {
  name: 'small',
  input: {
    kind: 'tokens',
    max: 10,
    rows: [
      { kind: 'flag', name: 'a' },
      { kind: 'flag', name: 'b' },
      { kind: 'flag', name: 'c' },
    ],
  },
  net: [
    { kind: 'embed', size: 4 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 5 },
    { kind: 'dense', size: 6, activation: 'relu' },
  ],
  head: { kind: 'tag', labels: ['x', 'y', 'z'] },
  quant: { kind: 'int6', qatFrom: 0.5 },
} as const satisfies CanonicalDefinition

// The SPEC section 11 sample: a shape row (2 slots, 13 rows) and hash(128, 2) (2 slots, 128 rows).
const sample = {
  name: 'my-model',
  input: { kind: 'tokens', max: 64, rows: [{ kind: 'shape' }, { kind: 'hash', buckets: 128, k: 2 }] },
  net: [
    { kind: 'embed', size: 20 },
    { kind: 'conv', taps: 3 },
    { kind: 'biScan', size: 20 },
    { kind: 'dense', size: 20, activation: 'relu' },
  ],
  head: { kind: 'tag', labels: ['start', 'inside', 'none'] },
  quant: { kind: 'int6', qatFrom: 0.7 },
} as const satisfies CanonicalDefinition

describe('plan', () => {
  it('counts parameters and multiply-adds by hand for every layer', () => {
    const result = plan(small)
    // embed: table 3 x 4 + bias 4; conv: kernel 3 x 4 + bias 4; biScan: 2 x (5 x 4 + 5 + 5 x 4 + 5);
    // dense: 6 x 10 + 6; tag: 3 x 6 + 3.
    expect(result.ops.map((op) => op.tensors.reduce((total, tensor) => total + tensor.length, 0))).toEqual([
      16, 16, 100, 66, 21,
    ])
    // embed 3 x 4, conv 3 x 4, biScan 4 x 5 x 4 + 2 x 5, dense 6 x 10, tag 6 x 3.
    expect(result.ops.map((op) => op.macs)).toEqual([12, 12, 90, 60, 18])
    expect(result.ops.map((op) => [op.inWidth, op.outWidth])).toEqual([
      [3, 4],
      [4, 4],
      [4, 10],
      [10, 6],
      [6, 3],
    ])
    expect(result.size).toBe(219)
    expect(result.macsPerToken).toBe(192)
    expect([result.slots, result.rows, result.maxTokens, result.outWidth]).toEqual([3, 3, 10, 3])
  })

  it('counts the SPEC sample by hand', () => {
    const result = plan(sample)
    // embed (13 + 128) x 20 + 20, conv 3 x 20 + 20, biScan 2 x (2 x 20 x 20 + 2 x 20), dense 20 x 40 + 20, tag 3 x 20 + 3.
    expect(result.size).toBe(2840 + 80 + 1680 + 820 + 63)
    // embed 4 x 20, conv 3 x 20, biScan 4 x 20 x 20 + 2 x 20, dense 20 x 40, tag 20 x 3.
    expect(result.macsPerToken).toBe(80 + 60 + 1640 + 800 + 60)
    // Every tensor but the table, ceil(6 * count / 8) each: embed bias 15, conv 45 + 15, biScan 4 x 300 + 4 x 15,
    // dense 600 + 15, tag 45 + 3.
    expect(budgetFloorBytes(result)).toBe(15 + 60 + 1260 + 615 + 48)
  })

  it.each([
    ['a pooled class head', { kind: 'pooled', labels: ['p', 'q'] }, 2 * 12 + 2, 12 + 12 * 2],
    ['a pooled values head', { kind: 'pooled', outputs: 3 }, 3 * 12 + 3, 12 + 12 * 3],
    ['a retrieve head', { kind: 'retrieve', size: 8 }, 8 * 12 + 8, 12 + 12 * 8],
  ] satisfies [string, Head, number, number][])('counts %s over mean and max pooling', (_name, head, params, macs) => {
    const result = plan({ ...small, head })
    const last = result.ops.at(-1)
    expect(last?.inWidth).toBe(6)
    expect(last?.tensors.map((tensor) => tensor.shape)).toEqual([[last?.outWidth, 12], [last?.outWidth]])
    expect(last?.tensors.reduce((total, tensor) => total + tensor.length, 0)).toBe(params)
    expect(last?.macs).toBe(macs)
  })

  it('names and places every tensor contiguously in the SPEC order', () => {
    const tensors = plan(small).ops.flatMap((op) => op.tensors)
    expect(tensors.map((tensor) => `${tensor.name} [${tensor.shape.join(', ')}]`)).toEqual([
      '0.embed.table [3, 4]',
      '0.embed.bias [4]',
      '1.conv.kernel [3, 4]',
      '1.conv.bias [4]',
      '2.biScan.forward.gateWeight [5, 4]',
      '2.biScan.forward.gateBias [5]',
      '2.biScan.forward.candidateWeight [5, 4]',
      '2.biScan.forward.candidateBias [5]',
      '2.biScan.backward.gateWeight [5, 4]',
      '2.biScan.backward.gateBias [5]',
      '2.biScan.backward.candidateWeight [5, 4]',
      '2.biScan.backward.candidateBias [5]',
      '3.dense.weight [6, 10]',
      '3.dense.bias [6]',
      '4.tag.weight [3, 6]',
      '4.tag.bias [3]',
    ])
    let offset = 0
    for (const tensor of tensors) {
      expect(tensor.offset).toBe(offset)
      expect(tensor.length).toBe(tensor.shape.reduce((product, dim) => product * dim, 1))
      offset += tensor.length
    }
  })
})

describe('definition JSON and hash', () => {
  it('writes the canonical JSON with sorted keys and no whitespace', () => {
    const definition = {
      quant: { qatFrom: 0.5, kind: 'int6' },
      net: [{ size: 2, kind: 'embed' }],
      name: 'hand',
      head: { labels: ['a', 'b'], kind: 'tag' },
      input: { rows: [{ name: 'on', kind: 'flag' }], max: 4, kind: 'tokens' },
    } as const satisfies CanonicalDefinition
    expect(definitionJson(definition)).toBe(
      '{"head":{"kind":"tag","labels":["a","b"]},"input":{"kind":"tokens","max":4,"rows":[{"kind":"flag","name":"on"}]},"name":"hand","net":[{"kind":"embed","size":2}],"quant":{"kind":"int6","qatFrom":0.5}}',
    )
  })

  it('leaves budgets out of the hash and hashes the canonical JSON bytes', () => {
    const withBudgets: ModelDefinition = { ...small, budgets: { brotliBytes: 1, macsPerToken: 1 } }
    expect(plan(withBudgets).hash).toBe(plan(small).hash)
    expect(plan(small).hash).toBe(hashBytes(new TextEncoder().encode(definitionJson(small))))
    expect(plan(small).hash).toBe(definitionHash(small))
    expect(plan(withBudgets).definition).toEqual(small)
  })

  it('moves the hash when a label changes', () => {
    expect(definitionHash({ ...small, head: { kind: 'tag', labels: ['x', 'y', 'w'] } })).not.toBe(definitionHash(small))
  })
})
