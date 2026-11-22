// The runtime part of the diagnostic registry: the codes that code reachable from `src/index.ts` reports, with why
// each happens and how to fix it, and the error it throws. Every shipped model bundles this file, so it holds these codes
// only; `src/errors.ts` adds the rest for the harness, the CLI and the docs (SPEC.md section 11).

import type { DiagnosticCode } from './errors.ts'
import type { Diagnostic } from './types.ts'

export interface DiagnosticText {
  readonly why: string
  readonly fix: string
}

export const runtimeDiagnostics = {
  DEFINE_NET_ORDER: {
    why: '`net` must start with exactly one `embed` layer, and `embed` may not appear anywhere else.',
    fix: 'Put one `layers.embed({ size })` first in `net` and remove any other `embed` layer.',
  },
  DEFINE_LAYER_SHAPE: {
    why: 'A layer has a size, tap count or activation it cannot run with.',
    fix: 'Use positive integer sizes, an odd `taps` of at least 1, and an activation from `relu`, `tanh` or `none`.',
  },
  DEFINE_FEATURE_ROW: {
    why: 'The token input cannot be featurized: it is not `features.tokens(...)`, `max` or `buckets` is not a positive integer, `k` is outside 1 to `buckets`, `rows` is empty or has an unknown kind, a flag name is empty, or a shape row or a flag name repeats.',
    fix: 'Give `features.tokens` a positive integer `max` and at least one row, keep `k` between 1 and `buckets`, use one `features.shape()` and distinct non-empty flag names.',
  },
  DEFINE_HEAD_LABELS: {
    why: 'The head cannot be built from its labels: fewer than two labels, a duplicate label, or both or neither of `labels` and `outputs`.',
    fix: 'Give the head two or more distinct `labels`, or for a pooled values head only `outputs`.',
  },
  DEFINE_BUDGET_EXCEEDED: {
    why: 'The layers already exceed a budget before any training: multiply-adds per token, or a packed int6 size that cannot fit the Brotli budget.',
    fix: 'Shrink a layer (embed size, scan size, dense size, hash buckets) or raise the budget in `budgets`.',
  },
  DEFINE_QUANT_INVALID: {
    why: '`quant` is not int6 quantization with `qatFrom` a finite share of the run from 0 to 1.',
    fix: 'Write `quant: int6({ qatFrom })` with `qatFrom` from 0 to 1, such as 0.7, or leave `quant` out for float32 weights.',
  },
  DEFINE_BUDGET_INVALID: {
    why: 'A budget is not a positive integer, so no size or multiply-add count can be compared against it.',
    fix: 'Give `budgets.brotliBytes` and `budgets.macsPerToken` positive integers, such as `{ brotliBytes: 5_000, macsPerToken: 3_200 }`.',
  },
  DEFINE_NAME_INVALID: {
    why: 'The model name names the weights file, `weights/<name>.bin`, and the package, so it must be a lowercase name that cannot leave the `weights/` folder.',
    fix: 'Use lowercase letters, digits and `-`, starting with a letter, at most 64 characters, such as `unit-phrases`.',
  },
  DEFINE_DATA_INVALID: {
    why: '`data` cannot generate or check the sets: `seed` is not a safe integer, a `minSize` count is not a positive integer, or a `generate` entry is not a function.',
    fix: 'Write `defineDataset({ seed: 1, minSize: { train, dev, test } })` with positive integer counts, and give `generate` only functions `(random) => examples`.',
  },
  DEFINE_TRAIN_INVALID: {
    why: '`train` cannot run: `seeds` is empty, repeats a seed or holds a non-integer, `epochs` or `batch` is not a positive integer, `learningRate` or `budgetSeconds` is not a finite number above 0, `warmup` is outside 0 up to 1, or `negatives` is not a positive integer (a retrieve head needs it).',
    fix: 'Write every option out, such as `{ seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 }`, and add `negatives: 8` for a retrieve head.',
  },
  DEFINE_GATE_INVALID: {
    why: '`gate` cannot compare scores: `floors` is not `promoted`, or `noise` is not a finite number of at least 0.',
    fix: "Write `gate: { floors: 'promoted', noise }` with `noise` at or above the measured seed spread, such as 0.05.",
  },
  DEFINE_PARITY_INVALID: {
    why: '`parity` is not an object, or its `tolerance` is not a finite number of at least 0, so no logit difference can be compared with it.',
    fix: 'Write `parity: { tolerance: 1e-3 }`, and raise it only with a measured reason.',
  },
  DEFINE_SHIP_INVALID: {
    why: '`ship` is present, and `brotliBytes` is not a positive integer or `files` is not a non-empty list of paths.',
    fix: "Write `ship: { brotliBytes: 40_000, files: ['dist/index.mjs'] }`, or leave `ship` out.",
  },
  DEFINE_EVAL_INVALID: {
    why: 'The eval cannot score: `metric` is not a function, `decode` is not a function, or `baselines` is not an object of functions.',
    fix: 'Give `metric: (pred, gold) => number`, an optional `decode: (raw, input) => result`, and `baselines` as named functions `(input) => result` (`{}` for none).',
  },
  DEFINE_SET_FOLDER: {
    why: 'Each set must live in its own folder: train in `data/train/`, dev in `data/dev/`, test in `data/test/`, each path written plainly, without `.` or `..` segments. The retrieve table lives inside the package, outside those folders.',
    fix: "Move the files and point `sets` at `data/train/*.jsonl`, `data/dev/*.jsonl` and `sealed('data/test/*.jsonl')`.",
  },
  DEFINE_EVAL_MODEL: {
    why: '`defineEval` takes the model definition first, so it can type the decode, the baselines and the metric from the head, and the eval definition second.',
    fix: "Import the model file's default export in the eval file and write `export default defineEval(model, { ... })`.",
  },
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
    why: 'The input is not a string or a `{ text, flags }` object, or a flag list does not have one entry per token.',
    fix: 'Pass a string, or `{ text, flags }` where each flag array has one boolean per token of `text`.',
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
    why: 'The model was destroyed with `model.destroy()`, which freed its GPU buffers and device, so it cannot run again.',
    fix: 'Call `destroy()` only when the model is no longer needed, or load the weights again with `loadModel`.',
  },
  RUN_TABLE_MISSING: {
    why: 'A retrieve model needs a table of rows to score the input against.',
    fix: 'Pass `table` to `loadModel`: the `{ id, text }` rows the model ranks.',
  },
  DATA_ROW_INVALID: {
    why: 'A data row is not valid JSON or does not have the `{ input, gold }` shape the head needs.',
    fix: 'Write one JSON object per line with `input` (text or `{ text, flags }`) and `gold` in the shape of the head.',
  },
  DATA_LABEL_UNKNOWN: {
    why: 'A gold label is not one of the head labels.',
    fix: 'Fix the label in the data, or add it to the head `labels` in the model file.',
  },
} as const satisfies Record<string, DiagnosticText>

/** A code that code reachable from `src/index.ts` may report. */
export type RuntimeCode = keyof typeof runtimeDiagnostics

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
] as const satisfies readonly RuntimeCode[]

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
export function diagnostic<C extends RuntimeCode>(
  code: C,
  message: string,
  location: DiagnosticLocation = {},
): Diagnostic & { readonly code: C } {
  const registered: RuntimeCode = code
  const { why, fix } = runtimeDiagnostics[registered]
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
export function engineError(code: RuntimeCode, message: string, location?: DiagnosticLocation): GpuEngineError {
  return new GpuEngineError(diagnostic(code, message, location))
}
