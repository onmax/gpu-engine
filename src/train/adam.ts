// Adam with linear warm-up and cosine decay (SPEC.md section 5, Trainer). Owner: T1.

export const ADAM_BETA1 = 0.9
export const ADAM_BETA2 = 0.999
export const ADAM_EPSILON = 1e-8

/**
 * First and second moment estimates, one per weight. `m` never exceeds the largest gradient, so float32 holds it. `v`
 * tracks the squared gradient, which passes the float32 maximum once a gradient passes about 1.8e19. It is rounded to
 * float32 like `m`, so every run that stays in range takes the same steps as with a float32 `v`, and kept in float64
 * so a value past the range stays finite instead of becoming Infinity and stopping the weight for good.
 */
export interface AdamState {
  readonly m: Float32Array
  readonly v: Float64Array
}

export function createAdam(size: number): AdamState {
  return { m: new Float32Array(size), v: new Float64Array(size) }
}

/**
 * The learning rate of step `step` (1 to `total`): linear warm-up to `rate` over the first `round(warmup * total)`
 * steps, then cosine decay from `rate` to 0 at step `total`. A one-step run has nothing to decay and uses `rate`.
 * Warm-up past `total` (only a `warmup` of 1 or more gets there) ends at `total`.
 */
export function scheduledRate(rate: number, warmup: number, step: number, total: number): number {
  if (total <= 1) return rate
  const warm = Math.min(Math.round(warmup * total), total)
  if (step <= warm) return (rate * step) / warm
  return rate * 0.5 * (1 + Math.cos((Math.PI * (step - warm)) / (total - warm)))
}

/**
 * One bias-corrected Adam step that also reports whether every updated weight stayed finite.
 * Callers whose weights started finite can use this to avoid a second full-array finiteness scan.
 * `ranges` limits the step to those weights (ascending `from, end` pairs, see src/train/live.ts); every weight outside
 * them must have a zero gradient and zero moments, which a step leaves alone anyway.
 */
export function adamStepChecked(
  state: AdamState,
  weights: Float32Array,
  grads: Float32Array,
  step: number,
  rate: number,
  ranges: Int32Array = Int32Array.of(0, weights.length),
): boolean {
  const { m, v } = state
  const correction1 = 1 - ADAM_BETA1 ** step
  const correction2 = 1 - ADAM_BETA2 ** step
  const oneMinusBeta1 = 1 - ADAM_BETA1
  const oneMinusBeta2 = 1 - ADAM_BETA2
  const count = weights.length
  let finite = true
  const skipZero =
    grads.length >= count &&
    m.length >= count &&
    v.length >= count &&
    Number.isFinite(rate) &&
    correction1 > 0 &&
    correction2 > 0
  if (skipZero) {
    for (let k = 0; k < ranges.length; k += 2) {
      const end = ranges[k + 1]!
      for (let index = ranges[k]!; index < end; index++) {
        const g = grads[index]!
        const mPrev = m[index]!
        const vPrev = v[index]!
        if (g === 0 && mPrev === 0 && vPrev === 0) continue
        const mi = ADAM_BETA1 * mPrev + oneMinusBeta1 * g
        const vi = ADAM_BETA2 * vPrev + oneMinusBeta2 * g * g
        m[index] = mi
        const rounded = Math.fround(vi)
        v[index] = Number.isFinite(rounded) ? rounded : vi
        const next = Math.fround(
          weights[index]! - (rate * (mi / correction1)) / (Math.sqrt(vi / correction2) + ADAM_EPSILON),
        )
        weights[index] = next
        if (!Number.isFinite(next)) finite = false
      }
    }
    return finite
  }
  for (let index = 0; index < count; index++) {
    const g = grads[index] ?? 0
    const mi = ADAM_BETA1 * (m[index] ?? 0) + oneMinusBeta1 * g
    const vi = ADAM_BETA2 * (v[index] ?? 0) + oneMinusBeta2 * g * g
    m[index] = mi
    const rounded = Math.fround(vi)
    v[index] = Number.isFinite(rounded) ? rounded : vi
    const next = Math.fround(
      (weights[index] ?? 0) - (rate * (mi / correction1)) / (Math.sqrt(vi / correction2) + ADAM_EPSILON),
    )
    weights[index] = next
    if (!Number.isFinite(next)) finite = false
  }
  return finite
}

/**
 * One bias-corrected Adam step: moves every weight against its gradient at learning rate `rate`. `step` counts from 1.
 * Updates `state` in place.
 */
export function adamStep(
  state: AdamState,
  weights: Float32Array,
  grads: Float32Array,
  step: number,
  rate: number,
): void {
  adamStepChecked(state, weights, grads, step, rate)
}
