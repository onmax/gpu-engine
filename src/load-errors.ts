// Diagnostics reachable from `loadModel` and `run`. Kept in its own module so shipped models tree-shake the
// define/eval/gold diagnostics in `src/runtime-errors.ts` (`runtimeDiagnostics` re-exports all of them).

import type { DiagnosticCode } from './errors.ts'
import type { Diagnostic } from './types.ts'

export interface DiagnosticText {
  readonly why: string
  readonly fix: string
}

export const loadDiagnostics = {
  DEFINE_NET_ORDER: {
    why: 'Only the first layer can embed tokens.',
    fix: 'Put one `layers.embed({ size })` first in `net`.',
  },
  DEFINE_LAYER_SHAPE: {
    why: 'Invalid size, taps or activation.',
    fix: 'Use positive integer sizes, an odd `taps` of at least 1 and `relu`, `tanh` or `none`.',
  },
  DEFINE_FEATURE_ROW: {
    why: 'Invalid token features.',
    fix: 'Give `features.tokens` positive integer `max` and `buckets`, 1 to `buckets` for `k` and nonempty rows with distinct flag names and at most one shape.',
  },
  DEFINE_HEAD_LABELS: {
    why: 'Invalid head labels or outputs.',
    fix: 'Use two or more distinct `labels` or, for pooled values, only `outputs`.',
  },
  DEFINE_QUANT_INVALID: {
    why: 'Invalid quantization.',
    fix: 'Use `int6({ qatFrom })` with `qatFrom` from 0 to 1 or omit `quant`.',
  },
  DEFINE_NAME_INVALID: {
    why: 'Invalid weights file name.',
    fix: 'Use 1 to 64 lowercase letters, digits and `-`, starting with a letter.',
  },
  WEIGHTS_FORMAT_INVALID: {
    why: 'Invalid weights file.',
    fix: 'Load `weights/<name>.bin` from `gpu-engine promote`.',
  },
  WEIGHTS_VERSION_UNSUPPORTED: {
    why: 'Unsupported weights version.',
    fix: 'Upgrade gpu-engine or export compatible weights.',
  },
  WEIGHTS_DEFINITION_MISMATCH: {
    why: 'Weights and definition disagree.',
    fix: 'Load matching weights or retrain with `gpu-engine loop`.',
  },
  RUN_BACKEND_UNAVAILABLE: {
    why: 'WebGPU unavailable.',
    fix: 'Use `cpu` or `auto`, or pass `gpu`.',
  },
  RUN_GPU_FAILED: {
    why: 'GPU lost or validation failed.',
    fix: 'Retry on CPU and check `gpu-engine parity`.',
  },
  RUN_INPUT_INVALID: {
    why: 'Invalid input or limit.',
    fix: 'Pass text or `{ text, flags }` with one boolean per token per flag. Only retrieve accepts a positive integer `limit`.',
  },
  RUN_OUTPUT_NONFINITE: {
    why: 'Nonfinite logit or score.',
    fix: 'Check `gpu-engine parity` and lower `train.learningRate` if weights overflow.',
  },
  RUN_FAILED: {
    why: 'Model execution failed.',
    fix: 'Run `gpu-engine inspect "<text>"` on the same input.',
  },
  RUN_MODEL_DESTROYED: {
    why: 'Model destroyed.',
    fix: 'Reload with `loadModel`.',
  },
  RUN_TABLE_MISSING: {
    why: 'Missing retrieve table.',
    fix: 'Pass `table` with `{ id, text }` rows to `loadModel`.',
  },
} as const satisfies Record<string, DiagnosticText>

/** A code reachable from `loadModel` and `run`. */
export type LoadCode = keyof typeof loadDiagnostics

/** The codes a load or a run returns (SPEC.md section 9): the weights file codes and every `RUN_*` code. */
export const runCodes = [
  'WEIGHTS_FORMAT_INVALID',
  'WEIGHTS_VERSION_UNSUPPORTED',
  'WEIGHTS_DEFINITION_MISMATCH',
  'RUN_BACKEND_UNAVAILABLE',
  'RUN_GPU_FAILED',
  'RUN_INPUT_INVALID',
  'RUN_OUTPUT_NONFINITE',
  'RUN_FAILED',
  'RUN_MODEL_DESTROYED',
  'RUN_TABLE_MISSING',
] as const satisfies readonly LoadCode[]

/** A code `loadModel` and `run` return. */
export type RunCode = (typeof runCodes)[number]

export function isRunCode(code: string): code is RunCode {
  return runCodes.some((run) => run === code)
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
  const { why, fix } = loadDiagnostics[registered]
  return { code, message, why, fix, ...location }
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
