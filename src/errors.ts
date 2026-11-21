// The diagnostic registry. Every code the library can report lives here with why it happens and how to fix it.
// Codes are named `<PREFIX>_<WHAT_FAILED>` (SPEC.md section 11). A unit that needs a new code appends one entry.

import type { Diagnostic } from './types.ts'

interface DiagnosticText {
  readonly why: string
  readonly fix: string
}

export const diagnostics = {
  DEFINE_NET_ORDER: {
    why: '`net` must start with exactly one `embed` layer, and `embed` may not appear anywhere else.',
    fix: 'Put one `layers.embed(size)` first in `net` and remove any other `embed` layer.',
  },
  DEFINE_LAYER_SHAPE: {
    why: 'A layer has a size, tap count or activation it cannot run with.',
    fix: 'Use positive integer sizes, an odd `taps` of at least 1, and an activation from `relu`, `tanh` or `none`.',
  },
  DEFINE_FEATURE_ROW: {
    why: 'The token input cannot be featurized: `max` or `buckets` is not a positive integer, `k` is outside 1 to `buckets`, `rows` is empty or has an unknown kind, a flag name is empty, or a shape row or a flag name repeats.',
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
  DEFINE_SET_FOLDER: {
    why: 'Each set must live in its own folder: train in `data/train/`, dev in `data/dev/`, test in `data/test/`.',
    fix: "Move the files and point `sets` at `data/train/*.jsonl`, `data/dev/*.jsonl` and `sealed('data/test/*.jsonl')`.",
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
    fix: 'Re-export the weights from the same definition, or run `gpu-engine promote` again to write a fresh file.',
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
  RUN_FAILED: {
    why: 'The model loaded, but running it failed for a reason no other run code covers, such as an op that throws.',
    fix: 'Run `gpu-engine inspect "<text>"` on the same input to see which step fails, and report it with the weights file.',
  },
  RUN_TABLE_MISSING: {
    why: 'A retrieve model needs a table of rows to score the input against.',
    fix: 'Pass `table` to `loadModel`: the `{ id, text }` rows the model ranks.',
  },
  PROJECT_FILE_MISSING: {
    why: 'The folder has no `*.model.ts` or no `*.eval.ts` file.',
    fix: 'Run the command in the model package folder, pass `--dir <path>`, or create the file with `gpu-engine new`.',
  },
  PROJECT_FILE_AMBIGUOUS: {
    why: 'The folder has more than one `*.model.ts` or more than one `*.eval.ts` file.',
    fix: 'Keep one model file and one eval file per package, or pass `--dir` to the package you mean.',
  },
  PROJECT_EXPORT_INVALID: {
    why: 'The model or eval file does not default-export the result of `defineModel` or `defineEval`.',
    fix: 'Write `export default defineModel({ ... })` in the model file and `export default defineEval({ ... })` in the eval file.',
  },
  DATA_SET_MISSING: {
    why: 'One of the train, dev or test sets has no files.',
    fix: 'Add JSONL files to the set folder, or declare a generator in `defineDataset` and run `gpu-engine loop` to write them.',
  },
  DATA_SET_TOO_SMALL: {
    why: 'A set has fewer examples than `minSize` asks for.',
    fix: 'Add examples or raise the generator count. Lower `minSize` only when the smaller set still measures the model.',
  },
  DATA_SPLIT_OVERLAP: {
    why: 'The same example, after normalising case and whitespace, appears in two sets, so a score there measures memory.',
    fix: 'Remove the shared examples from one of the sets. Change the test set only by hand, then delete its lock entry and rerun.',
  },
  DATA_GROUP_SHARED: {
    why: 'A declared group appears in more than one set, so the split does not test anything new.',
    fix: 'Move every example of the group into one set.',
  },
  DATA_VOCAB_SHARED: {
    why: 'A declared vocabulary word appears in more than one set, so the model can pass by memorising words.',
    fix: 'Split the vocabulary so each word belongs to one set, or drop the word from the `vocab` field of those rows when sharing it is intended.',
  },
  DATA_HASH_CHANGED: {
    why: 'A data file no longer matches the hash recorded in `data.lock.json`.',
    fix: 'Restore the file. If the change is intended, delete that set from `data.lock.json` by hand and rerun to record the new hash.',
  },
  DATA_TEST_READ: {
    why: 'Something other than `promote` read or referenced the sealed test set.',
    fix: "Remove the reference. Only the `sealed('data/test/...')` call in the eval file may name the test folder, and only `gpu-engine promote` reads it.",
  },
  DATA_TEST_PRINTED: {
    why: 'A test example or a test-only field was about to be printed or written to a file.',
    fix: 'Report test results as per-set aggregates only. Tries rows hold dev scores only.',
  },
  DATA_ROW_INVALID: {
    why: 'A data row is not valid JSON or does not have the `{ input, gold }` shape the head needs.',
    fix: 'Write one JSON object per line with `input` (text or `{ text, flags }`) and `gold` in the shape of the head.',
  },
  DATA_LABEL_UNKNOWN: {
    why: 'A gold label is not one of the head labels.',
    fix: 'Fix the label in the data, or add it to the head `labels` in the model file.',
  },
  BUDGET_BYTES_EXCEEDED: {
    why: 'The Brotli-compressed weights are larger than `budgets.brotliBytes`.',
    fix: 'Shrink the model (hash buckets, layer sizes) or raise the budget.',
  },
  GATE_FLOOR_FAILED: {
    why: 'A set scored below the last promoted score minus the gate noise.',
    fix: 'Keep tuning on dev with `gpu-engine loop` until every set is back above its floor.',
  },
  GATE_FILE_INVALID: {
    why: '`gate.json` is not `{ level, promoted }` with `promoted` null or a promoted entry with dev and test scores.',
    fix: 'Restore `gate.json` from history. Only `gpu-engine promote` and `promote --seal` write it.',
  },
  PROMOTE_CANDIDATE_MISSING: {
    why: 'There is no candidate to promote.',
    fix: 'Run `gpu-engine loop` first. It writes the candidate that `promote` scores.',
  },
  PROMOTE_CANDIDATE_STALE: {
    why: 'The model definition or the data changed after the candidate was trained.',
    fix: 'Run `gpu-engine loop` to train a fresh candidate, then promote.',
  },
  PROMOTE_SCORE_FAILED: {
    why: '`metric`, `decode` or a baseline threw while `promote` scored a test set. Its message is not shown, since it can quote a test example.',
    fix: 'Make `metric`, `decode` and the baselines return a value for every input and gold the head can produce, check them on dev with `gpu-engine loop --fail`, then promote again.',
  },
  PROMOTE_OUTSIDE_CI: {
    why: 'The test set is sealed at level 3, so `promote` only runs in CI.',
    fix: 'Run the `promote` workflow in CI. It holds the key in the `GPU_ENGINE_TEST_KEY` secret.',
  },
  SEAL_KEY_MISSING: {
    why: 'The test set is encrypted and no key was given.',
    fix: 'Set `GPU_ENGINE_TEST_KEY` in the CI secret store. The key never goes into the repository.',
  },
  SEAL_KEY_INVALID: {
    why: 'The key is not 64 hex characters, or it does not decrypt the sealed test set.',
    fix: 'Set `GPU_ENGINE_TEST_KEY` to the key written by `gpu-engine promote --seal`.',
  },
  SEAL_REFUSED: {
    why: '`promote --seal` cannot seal this package: it is already at level 3, a sealed file or `.github/workflows/promote.yml` already exists, or the key path is inside the working tree or names a file that exists.',
    fix: 'Seal once per package. Pass `--key-out` with a new file outside the repository, and move an existing promote workflow aside first.',
  },
  SEAL_PLAINTEXT_FOUND: {
    why: 'The package is sealed at level 3, but a plaintext test file is in the test folder, where any agent can read it.',
    fix: 'Delete the plaintext file. The sealed `.enc` file beside it holds the test set, and only the promote workflow in CI decrypts it.',
  },
  SEAL_LOCK_INVALID: {
    why: 'The test entry of `data.lock.json` does not describe the sealed files: it is missing, names a file that is not sealed, or lacks a `plaintext` hash. A sealed set cannot be fingerprinted again without the key.',
    fix: 'Restore `data.lock.json` and the `.enc` files from the commit that sealed them.',
  },
  SEAL_WORKFLOW_MISSING: {
    why: 'The package is sealed at level 3, but `.github/workflows/promote.yml` is missing or does not run `gpu-engine promote` with `GPU_ENGINE_TEST_KEY`, so nothing can promote it.',
    fix: 'Restore `.github/workflows/promote.yml` from the commit that sealed the test set.',
  },
  VERIFY_SCORE_CHANGED: {
    why: 'Re-scoring the committed weights on dev does not give the scores in `report.json`.',
    fix: 'Run `gpu-engine promote` again to write a report for these weights. Never edit `report.json` by hand.',
  },
  VERIFY_WEIGHTS_CHANGED: {
    why: 'The committed weights do not match the hash in `report.json`.',
    fix: 'Restore the promoted weights, or run `gpu-engine promote` again.',
  },
  VERIFY_FILE_STALE: {
    why: 'A generated file (`MODEL_CARD.md`, `RESULTS.md`, `src/weights.ts`) does not match what the report regenerates.',
    fix: 'Run `gpu-engine promote` again. Never edit generated files by hand.',
  },
  VERIFY_READS_MISSING: {
    why: '`reads.jsonl` has fewer test reads than the report counts.',
    fix: 'Restore `reads.jsonl` from history. The read log is append-only.',
  },
  VERIFY_REPORT_INVALID: {
    why: '`report.json` is missing or is not the report `gpu-engine promote` writes.',
    fix: 'Run `gpu-engine promote` to write it, or restore it from history. Never edit `report.json` by hand.',
  },
  PARITY_ADAPTER_MISSING: {
    why: 'No WebGPU adapter was found, so the WGSL output cannot be compared.',
    fix: 'Install the `webgpu` package and a Vulkan driver (on Linux, `apt-get install mesa-vulkan-drivers` for lavapipe).',
  },
  PARITY_DECODE_DIFFERS: {
    why: 'The WGSL and CPU outputs decode to different results on a fixture.',
    fix: 'Find the layer that diverges with the layer tests in `test/gpu`, and fix its WGSL template.',
  },
  PARITY_TOLERANCE_EXCEEDED: {
    why: 'The largest logit difference between WGSL and CPU is above `parity.tolerance`.',
    fix: 'Fix the diverging WGSL template. Raise `parity.tolerance` only with a measured reason.',
  },
  SHIP_SIZE_EXCEEDED: {
    why: 'The built model package, with its weights, is larger than `ship.brotliBytes` after Brotli.',
    fix: 'Shrink the model or the decode code, or raise `ship.brotliBytes`.',
  },
  SHIP_PACKAGE_INVALID: {
    why: 'The ship checks read what the package ships from `package.json` and `npm pack --dry-run --json`, and one of them is missing, does not parse or failed.',
    fix: 'Run doctor in the model package folder, fix `package.json` until `npm pack --dry-run` lists its files, and check that `npm` is on the PATH.',
  },
  SHIP_DEPENDENCY_FOUND: {
    why: 'The model package declares a runtime dependency (`dependencies`, `peerDependencies`, `optionalDependencies` or `bundleDependencies`), or a shipped script imports another module. The shipped model must have zero runtime dependencies.',
    fix: 'Move the package to `devDependencies` and bundle what the model needs into the build with `npm run build`.',
  },
  SHIP_BUILD_STALE: {
    why: 'The package has promoted weights, but no packed file holds them, so the build predates the promotion and the size check would measure a model without its weights.',
    fix: 'Run `npm run build` after `gpu-engine promote`, then run doctor again.',
  },
  SHIP_FILE_NOT_ALLOWED: {
    why: 'The packed model package contains a file outside `ship.files`.',
    fix: 'Add the file to `files` in package.json only if it must ship, and list it in `ship.files`; otherwise exclude it.',
  },
  NEW_NAME_INVALID: {
    why: 'The model name becomes the package name, the file names and the weights file name, so it must be a lowercase npm package name without a scope.',
    fix: 'Use lowercase letters, digits and `-`, starting with a letter, at most 64 characters, such as `unit-phrases`.',
  },
  NEW_TARGET_EXISTS: {
    why: '`gpu-engine new` writes a fresh package and never overwrites a file, and the target folder already holds files.',
    fix: 'Pick another name, pass `--dir` to create the package somewhere else, or remove the folder first.',
  },
  CLI_COMMAND_UNKNOWN: {
    why: 'The command is not one of `new`, `loop`, `promote`, `parity`, `inspect` or `doctor`.',
    fix: 'Run `gpu-engine --help` to see the commands.',
  },
  CLI_FLAG_INVALID: {
    why: 'A flag is unknown for this command, is missing its value, or a required argument is missing.',
    fix: 'Run `gpu-engine <command> --help` to see its arguments and flags.',
  },
} as const satisfies Record<string, DiagnosticText>

export type DiagnosticCode = keyof typeof diagnostics

/** Where a diagnostic points, when it points at a file. */
export interface DiagnosticLocation {
  readonly file?: string
  readonly line?: number
}

/** Builds a diagnostic for `code` with its registered why and fix. `message` names files and counts, never examples. */
export function diagnostic(code: DiagnosticCode, message: string, location: DiagnosticLocation = {}): Diagnostic {
  const { why, fix } = diagnostics[code]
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
export function engineError(code: DiagnosticCode, message: string, location?: DiagnosticLocation): GpuEngineError {
  return new GpuEngineError(diagnostic(code, message, location))
}

/** Formats a diagnostic the way the CLI prints it. */
export function formatDiagnostic(entry: Diagnostic): string {
  const where = entry.file === undefined ? '' : ` (${entry.file}${entry.line === undefined ? '' : `:${entry.line}`})`
  return `${entry.code}${where}: ${entry.message}\n  why: ${entry.why}\n  fix: ${entry.fix}`
}
