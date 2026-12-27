import { expect, it } from 'vite-plus/test'
import { plan } from '../../src/kit/plan.ts'
import type { CanonicalDefinition } from '../../src/types.ts'

// Keep this module isolated from the registry so unrelated imports cannot initialize it.
it('includes diagnostic guidance when imported on its own', () => {
  const definition: CanonicalDefinition = {
    name: 'BAD',
    input: { kind: 'tokens', max: 1, rows: [{ kind: 'flag', name: 'x' }] },
    net: [{ kind: 'embed', size: 2 }],
    head: { kind: 'tag', labels: ['a', 'b'] },
  }
  expect(() => plan(definition)).toThrow(
    expect.objectContaining({
      diagnostic: expect.objectContaining({
        code: 'DEFINE_NAME_INVALID',
        why: expect.stringContaining('weights paths'),
        fix: expect.stringContaining('lowercase'),
      }),
    }),
  )
})
