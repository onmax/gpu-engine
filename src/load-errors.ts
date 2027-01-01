// Diagnostics reachable from `loadModel` and `run`. Kept in its own module so shipped models tree-shake the
// define/eval/gold diagnostics in `src/runtime-errors.ts` (`runtimeDiagnostics` re-exports all of them).

import type { DiagnosticCode } from './errors.ts'
import type { Diagnostic } from './types.ts'

export interface DiagnosticText {
  readonly why: string
  readonly fix: string
}

export const loadDiagnostics = {
  WEIGHTS_FORMAT_INVALID: {
    why: 'Invalid weights header, length or tensor record.',
    fix: 'Load `weights/<name>.bin` from `gpu-engine promote` or check SPEC.md section 5.',
  },
  WEIGHTS_VERSION_UNSUPPORTED: {
    why: 'Unsupported weights version.',
    fix: 'Upgrade gpu-engine or export a supported version.',
  },
  WEIGHTS_DEFINITION_MISMATCH: {
    why: 'The definition hash or tensor shapes disagree.',
    fix: 'Load matching weights. Model changes are expected while tuning. Run `gpu-engine loop` and promote once when done.',
  },
  RUN_BACKEND_UNAVAILABLE: {
    why: 'No WebGPU adapter is available.',
    fix: 'Use `auto` or `cpu`, or supply `gpu` from the Node `webgpu` package.',
  },
  RUN_GPU_FAILED: {
    why: 'GPU device loss or validation failure.',
    fix: 'Retry on CPU and check WGSL with `gpu-engine parity`.',
  },
  RUN_INPUT_INVALID: {
    why: 'Invalid input, flags or retrieval limit.',
    fix: 'Pass text or `{ text, flags }` with one boolean per token per flag. Only retrieve accepts a positive integer `limit`.',
  },
  RUN_OUTPUT_NONFINITE: {
    why: 'A logit or score overflowed or became NaN.',
    fix: 'Check `gpu-engine parity` and retrain with a lower `train.learningRate`.',
  },
  RUN_FAILED: {
    why: 'Unexpected inference failure.',
    fix: 'Run `gpu-engine inspect "<text>"` and report the failure with the weights.',
  },
  RUN_MODEL_DESTROYED: {
    why: '`destroy()` released the model.',
    fix: 'Reload with `loadModel` before running again.',
  },
  RUN_HEAD_MISSING: {
    why: 'The package was built from a tag or pooled model.',
    fix: 'Build the package from a retrieve model, or use `loadModel` from `gpu-engine`.',
  },
  RUN_TABLE_MISSING: {
    why: 'Retrieval needs a table.',
    fix: 'Pass `table` rows with `{ id, text }` to `loadModel`.',
  },
} as const satisfies Record<string, DiagnosticText>

/** Definition codes thrown by `plan` and `rowLayout`. Their why/fix prose lives in `src/runtime-errors.ts`. */
export type PlanCode =
  | 'DEFINE_NET_ORDER'
  | 'DEFINE_LAYER_SHAPE'
  | 'DEFINE_FEATURE_ROW'
  | 'DEFINE_HEAD_LABELS'
  | 'DEFINE_QUANT_INVALID'
  | 'DEFINE_NAME_INVALID'

/** A code `loadModel` and `run` return (SPEC.md section 9): the weights file codes and every `RUN_*` code. */
export type RunCode = keyof typeof loadDiagnostics

/** A code reachable from `loadModel`, `run`, `plan` and `rowLayout`. */
export type LoadCode = RunCode | PlanCode

export function isRunCode(code: string): code is RunCode {
  return Object.hasOwn(loadDiagnostics, code)
}

let planDiagnostics: Readonly<Record<PlanCode, DiagnosticText>> | undefined

/** Registers the why/fix prose for `PlanCode` entries when `src/runtime-errors.ts` loads. */
export function registerPlanDiagnostics(entries: Readonly<Record<PlanCode, DiagnosticText>>): void {
  planDiagnostics = entries
}

/** Where a diagnostic points, when it points at a file. */
export interface DiagnosticLocation {
  readonly file?: string
  readonly line?: number
}

/** Builds a run-time diagnostic for `code` with its registered why and fix. `message` names files and counts, never examples. */
export function diagnostic<C extends LoadCode>(
  code: C,
  message: string,
  location: DiagnosticLocation = {},
): Diagnostic & { readonly code: C } {
  const registered: LoadCode = code
  const text = isRunCode(registered) ? loadDiagnostics[registered] : planDiagnostics?.[registered]
  return { code, message, why: text?.why ?? '', fix: text?.fix ?? '', ...location }
}

/** Thrown at define time and by harness commands. Run-time code returns `[error, data]` instead. */
export class GpuEngineError extends Error {
  readonly diagnostic: Diagnostic

  constructor(entry: Diagnostic) {
    super(`${entry.code}: ${entry.message}`)
    this.name = 'GpuEngineError'
    this.diagnostic = entry
  }

  get code(): DiagnosticCode {
    return this.diagnostic.code
  }
}

/** Shorthand for `new GpuEngineError(diagnostic(code, message, location))`. */
export function engineError(code: LoadCode, message: string, location?: DiagnosticLocation): GpuEngineError {
  return new GpuEngineError(diagnostic(code, message, location))
}
