import { describe, expect, it } from 'vite-plus/test'
import { adamStep, adamStepChecked, createAdam, scheduledRate } from '../../src/train/adam.ts'

describe('learning rate schedule', () => {
  // 100 steps, warm-up 0.1: W = 10.
  it('climbs linearly during warm-up', () => {
    expect(scheduledRate(0.02, 0.1, 1, 100)).toBeCloseTo(0.002, 12)
    expect(scheduledRate(0.02, 0.1, 5, 100)).toBeCloseTo(0.01, 12)
  })

  it('is the full rate at the end of warm-up', () => {
    expect(scheduledRate(0.02, 0.1, 10, 100)).toBe(0.02)
  })

  it('decays along a cosine to half the rate midway and to 0 at the last step', () => {
    expect(scheduledRate(0.02, 0.1, 55, 100)).toBeCloseTo(0.01, 12)
    expect(scheduledRate(0.02, 0.1, 100, 100)).toBeCloseTo(0, 12)
    expect(scheduledRate(0.02, 0.1, 99, 100)).toBeGreaterThan(0)
  })

  it('rounds the warm-up steps and starts decaying at once without warm-up', () => {
    // warmup 0.25 of 7 steps rounds to 2.
    expect(scheduledRate(1, 0.25, 2, 7)).toBe(1)
    expect(scheduledRate(1, 0.25, 3, 7)).toBeLessThan(1)
    expect(scheduledRate(1, 0, 1, 4)).toBeCloseTo((1 + Math.cos(Math.PI / 4)) / 2, 12)
  })

  it('uses the full rate on the only step of a one-step run, with or without warm-up', () => {
    expect(scheduledRate(0.02, 0, 1, 1)).toBe(0.02)
    expect(scheduledRate(0.02, 0.5, 1, 1)).toBe(0.02)
    expect(scheduledRate(0.02, 0.9, 1, 1)).toBe(0.02)
  })

  it('never returns 0 or NaN before the last step when warm-up covers the whole run', () => {
    // warmup 0.9 of 2 steps rounds to 2: W = total.
    expect(scheduledRate(1, 0.9, 1, 2)).toBe(0.5)
    expect(scheduledRate(1, 0.9, 2, 2)).toBe(1)
    for (const total of [1, 2, 3, 5]) {
      for (const warmup of [0, 0.3, 0.5, 0.99]) {
        for (let step = 1; step <= total; step++) {
          const rate = scheduledRate(1, warmup, step, total)
          expect(Number.isFinite(rate), `warmup ${warmup}, step ${step} of ${total}`).toBe(true)
          if (step < total || total === 1) expect(rate, `warmup ${warmup}, step ${step} of ${total}`).toBeGreaterThan(0)
        }
      }
    }
  })
})

describe('Adam', () => {
  it('moves each weight by about the rate on the first step, whatever the gradient size', () => {
    const state = createAdam(3)
    const weights = Float32Array.from([1, 1, 1])
    adamStep(state, weights, Float32Array.from([0.5, -2, 0]), 1, 0.1)
    expect(weights[0]).toBeCloseTo(0.9, 6)
    expect(weights[1]).toBeCloseTo(1.1, 6)
    expect(weights[2]).toBe(1)
  })

  it('keeps bias-corrected moments across steps', () => {
    const state = createAdam(1)
    const weights = Float32Array.from([0])
    adamStep(state, weights, Float32Array.from([1]), 1, 0.01)
    adamStep(state, weights, Float32Array.from([1]), 2, 0.01)
    // A constant gradient gives m-hat = v-hat = 1, so every step is the rate.
    expect(weights[0]).toBeCloseTo(-0.02, 6)
    expect(state.m[0]).toBeCloseTo(0.19, 6)
    expect(state.v[0]).toBeCloseTo(0.001999, 6)
  })

  it('rounds the second moment to float32 while float32 holds it', () => {
    const state = createAdam(1)
    adamStep(state, Float32Array.from([0]), Float32Array.from([1]), 1, 0.01)
    expect(state.v[0]).toBe(Math.fround(0.001))
    expect(state.v[0]).not.toBe(0.001)
  })

  it('keeps moving a weight whose squared gradient is past the float32 range', () => {
    const state = createAdam(2)
    const weights = Float32Array.from([0, 0])
    // 1e21 squares past float32 on the first step; the largest float32 gradient squares past it on every step.
    const grads = Float32Array.from([1e21, -3.4028234663852886e38])
    for (let step = 1; step <= 3; step++) {
      adamStep(state, weights, grads, step, 0.1)
      // A constant gradient moves the weight by the rate on every step.
      expect(weights[0], `step ${step}`).toBeCloseTo(-0.1 * step, 6)
      expect(weights[1], `step ${step}`).toBeCloseTo(0.1 * step, 6)
      expect(
        state.v.every((value) => Number.isFinite(value)),
        `step ${step}`,
      ).toBe(true)
    }
  })

  it('reports non-finite updated weights and skips untouched zero weights', () => {
    const state = createAdam(2)
    const weights = Float32Array.from([1, 2])
    expect(adamStepChecked(state, weights, Float32Array.from([0.5, 0]), 1, 0.1)).toBe(true)
    expect(weights[1]).toBe(2)
    expect(state.m[1]).toBe(0)
    expect(state.v[1]).toBe(0)
    expect(adamStepChecked(state, weights, Float32Array.from([Number.NaN, 0]), 2, 0.1)).toBe(false)
  })
})
