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
    why: 'The bytes are not a gpu-engine weights file: the magic, a length or a tensor record is wrong.',
    fix: 'Load the `weights/<name>.bin` file written by `gpu-engine promote`, or re-export it with the byte layout in SPEC.md section 5.',
  },
  WEIGHTS_VERSION_UNSUPPORTED: {
    why: 'The weights file uses a format version this runtime does not read.',
    fix: 'Upgrade gpu-engine, or re-export the weights with the format version this runtime reads.',
  },
  WEIGHTS_DEFINITION_MISMATCH: {
    why: 'The definition hash or a tensor shape in the file does not match the definition the file carries.',
    fix: 'Load weights trained from this definition. In a model package a changed model file is expected while tuning: run `gpu-engine loop` to train a candidate from it, and promote once when the tuning is done, not after every try.',
  },
  RUN_BACKEND_UNAVAILABLE: {
    why: 'The requested backend cannot run here: WebGPU is missing or no adapter was found.',
    fix: "Use `backend: 'auto'` or `'cpu'`, or pass a WebGPU entry point as `gpu` (in Node, the `webgpu` package).",
  },
  RUN_GPU_FAILED: {
    why: 'The GPU device was lost or reported a validation error while running the model.',
    fix: "Retry with `backend: 'cpu'`, and run `gpu-engine parity` to check the WGSL output.",
  },
  RUN_INPUT_INVALID: {
    why: 'The input is not a string or a `{ text, flags }` object, a flag list does not have one entry per token, or `limit` is not a positive integer or was passed to a model without a `retrieve` head.',
    fix: 'Pass a string, or `{ text, flags }` where each flag array has one boolean per token of `text`. Pass `limit` as a positive integer, and only to a `retrieve` model.',
  },
  RUN_OUTPUT_NONFINITE: {
    why: 'The model produced a logit or a score that is not a finite number, so decoding it would give a label chosen by accident or `Infinity`.',
    fix: 'Check the weights file with `gpu-engine parity`; weights this large overflow float32, so retrain with a lower `train.learningRate`.',
  },
  RUN_FAILED: {
    why: 'The model loaded, but running it failed for a reason no other run code covers, such as an op that throws.',
    fix: 'Run `gpu-engine inspect "<text>"` on the same input to see which step fails, and report it with the weights file.',
  },
  RUN_MODEL_DESTROYED: {
    why: 'The model was destroyed with `model.destroy()`, which freed its GPU buffers (and the device, if the model opened it), so it cannot run again.',
    fix: 'Call `destroy()` only when the model is no longer needed, or load the weights again with `loadModel`.',
  },
  RUN_TABLE_MISSING: {
    why: 'A retrieve model needs a table of rows to score the input against.',
    fix: 'Pass `table` to `loadModel`: the `{ id, text }` rows the model ranks.',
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
