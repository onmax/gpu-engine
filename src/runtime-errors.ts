// The runtime part of the diagnostic registry: the codes that code reachable from `src/index.ts` reports, with why
// each happens and how to fix it, and the error it throws. `src/load-errors.ts` holds the subset reachable from
// `loadModel` so shipped models tree-shake define/eval/gold diagnostics; `src/errors.ts` adds the harness codes
// (SPEC.md section 11).

import {
  diagnostic,
  engineError,
  GpuEngineError,
  isRunCode,
  loadDiagnostics,
  registerPlanDiagnostics,
  type DiagnosticLocation,
  type DiagnosticText,
  type LoadCode,
  type PlanCode,
  type RunCode,
} from './load-errors.ts'

export {
  diagnostic,
  engineError,
  GpuEngineError,
  isRunCode,
  type DiagnosticLocation,
  type DiagnosticText,
  type LoadCode,
  type PlanCode,
  type RunCode,
}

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
  'RUN_HEAD_MISSING',
  'RUN_TABLE_MISSING',
] as const satisfies readonly RunCode[]

/** Definition codes thrown by `plan` and `rowLayout`; `loadModel` wraps them into `WEIGHTS_FORMAT_INVALID`. */
const planDiagnostics = {
  DEFINE_NET_ORDER: {
    why: 'Only the first layer may embed tokens.',
    fix: 'Put one `layers.embed({ size })` first in `net`.',
  },
  DEFINE_LAYER_SHAPE: {
    why: 'Invalid layer size, taps or activation.',
    fix: 'Use positive integer sizes, an odd `taps` of at least 1 and `relu`, `tanh` or `none`.',
  },
  DEFINE_FEATURE_ROW: {
    why: 'Invalid token limits or feature rows.',
    fix: 'Give `features.tokens` a positive integer `max`, at least one row, 1 ≤ k ≤ buckets, at most one shape row and unique nonempty flag names.',
  },
  DEFINE_HEAD_LABELS: {
    why: 'Invalid head labels or outputs.',
    fix: 'Supply two or more distinct `labels` or, for pooled values, only `outputs`.',
  },
  DEFINE_QUANT_INVALID: {
    why: 'Invalid int6 schedule.',
    fix: 'Use `int6({ qatFrom })` with 0 ≤ qatFrom ≤ 1 or omit `quant` for float32.',
  },
  DEFINE_NAME_INVALID: {
    why: 'The name must be safe for weights paths.',
    fix: 'Use up to 64 lowercase letters, digits and `-`, starting with a letter.',
  },
} as const satisfies Record<PlanCode, DiagnosticText>

export function ensurePlanDiagnostics(): void {
  registerPlanDiagnostics(planDiagnostics)
}

ensurePlanDiagnostics()

/** Codes only reported by `defineModel` budget checks, `defineEval` and head gold checks, never by `loadModel`. */
const evalDiagnostics = {
  DEFINE_BUDGET_EXCEEDED: {
    why: 'The layers already exceed a budget before any training: multiply-adds per token, or a packed int6 size that cannot fit the Brotli budget.',
    fix: 'Shrink a layer (embed size, scan size, dense size, hash buckets) or raise the budget in `budgets`.',
  },
  DEFINE_BUDGET_INVALID: {
    why: 'A budget is not a positive integer, so no size or multiply-add count can be compared against it.',
    fix: 'Give `budgets.brotliBytes` and `budgets.macsPerToken` positive integers, such as `{ brotliBytes: 5_000, macsPerToken: 3_200 }`.',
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
  DATA_ROW_INVALID: {
    why: 'A data row is not valid JSON or does not have the `{ input, gold }` shape the head needs.',
    fix: 'Write one JSON object per line with `input` (text or `{ text, flags }`) and `gold` in the shape of the head.',
  },
  DATA_LABEL_UNKNOWN: {
    why: 'A gold label is not one of the head labels.',
    fix: 'Fix the label in the data, or add it to the head `labels` in the model file.',
  },
} as const satisfies Record<string, DiagnosticText>

export const runtimeDiagnostics: Readonly<Record<LoadCode | EvalCode, DiagnosticText>> = /* @__PURE__ */ Object.assign(
  {},
  planDiagnostics,
  loadDiagnostics,
  evalDiagnostics,
)

/** A code only reported by `defineModel` budgets, `defineEval` and head gold checks. */
export type EvalCode = keyof typeof evalDiagnostics

/** Builds a `GpuEngineError` for define/eval/gold codes that `loadModel` never throws. */
export function evalError(code: EvalCode, message: string, location: DiagnosticLocation = {}): GpuEngineError {
  const { why, fix } = evalDiagnostics[code]
  return new GpuEngineError({ code, message, why, fix, ...location })
}
