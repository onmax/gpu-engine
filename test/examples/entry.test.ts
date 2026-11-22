import { describe, expect, it } from 'vite-plus/test'

const heads = ['tag', 'pooled', 'retrieve'] as const

describe('the shipped entry of every example', () => {
  it.each(heads)('%s: load() runs on the CPU, and destroy() ends its runs with RUN_MODEL_DESTROYED', async (head) => {
    const entry: {
      load(options: { backend: 'cpu' }): Promise<{
        run(text: string): Promise<readonly [{ readonly code: string } | undefined, unknown]>
        destroy?: () => Promise<void>
      }>
    } = await import(`../../examples/${head}/src/index.ts`)
    const loaded = await entry.load({ backend: 'cpu' })
    const [before] = await loaded.run('add two cups of flour')
    expect(before).toBeUndefined()
    expect(loaded.destroy).toEqual(expect.any(Function))
    await loaded.destroy?.()
    const [after] = await loaded.run('add two cups of flour')
    expect(after?.code).toBe('RUN_MODEL_DESTROYED')
  })
})
