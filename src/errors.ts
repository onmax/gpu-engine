// The diagnostic registry. Every code the library can report lives here with why it happens and how to fix it.
// Codes are named `<PREFIX>_<WHAT_FAILED>` (SPEC.md section 11). The codes the runtime reports live in
// `src/runtime-errors.ts`, which every shipped model bundles; this file adds the rest and is never reachable from
// `src/index.ts`. A unit that needs a new code appends one entry to the file its code is reachable from.

import { type DiagnosticLocation, type DiagnosticText, GpuEngineError, runtimeDiagnostics } from './runtime-errors.ts'
import type { Diagnostic } from './types.ts'

export type { DiagnosticLocation } from './runtime-errors.ts'
export { GpuEngineError } from './runtime-errors.ts'

const harnessDiagnostics = {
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
    fix: 'Write `export default defineModel({ ... })` in the model file and `export default defineEval(model, { ... })` in the eval file.',
  },
  PROJECT_IMPORT_FAILED: {
    why: 'The model or eval file threw while it was imported: a syntax error, a missing import, or code at the top level that fails.',
    fix: 'Run `node <file>` to see the full error, fix the file, then run the command again.',
  },
  PROJECT_STATE_INVALID: {
    why: 'A file the harness keeps for itself, `tries.jsonl` or `.gpu-engine/candidate.json`, does not parse or has another shape: a line a killed `loop` left half-written, a hand edit, or a file written by an older version. A `candidate.json` whose `weights` hash is not that of `candidate.bin` belongs to other weights.',
    fix: 'For `tries.jsonl`, restore it from git or delete the broken line; the harness only appends to it. For `.gpu-engine/candidate.json`, run `gpu-engine loop` to write a fresh candidate.',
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
  DATA_GENERATOR_CHANGED: {
    why: 'A train or dev generator no longer writes the file it wrote before. Generators only run into an empty folder, so without this check `loop` would keep training on the old rows and ignore the edit.',
    fix: 'Run `gpu-engine loop --regenerate train` (or `dev`, or `train,dev`) to rewrite the file and its lock entry, or undo the generator change. The test set is never regenerated.',
  },
  DATA_TEST_READ: {
    why: 'Something other than `promote` read or referenced the sealed test set.',
    fix: "Remove the reference. Only the `sealed('data/test/...')` call in the eval file may name the test folder, and only `gpu-engine promote` reads it.",
  },
  DATA_TEST_PRINTED: {
    why: 'A test example or a test-only field was about to be printed or written to a file, or the package code wrote one into a file the promote workflow commits.',
    fix: 'Report test results as per-set aggregates only. Tries rows hold dev scores only. Never print or write from `metric`, `decode` or a baseline.',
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
  TRAIN_DIVERGED: {
    why: 'Every checkpoint of a seed holds a weight that is not finite, or scores a dev loss that is not finite: the loss stopped being finite and training never recovered, so there are no weights to keep.',
    fix: 'Lower `train.learningRate` or raise `train.warmup`, then run `gpu-engine loop` again.',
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
    why: '`metric`, `decode` or a baseline threw while `promote` scored a test set, or the package code raised an unhandled promise rejection or an uncaught exception after the read. Its message is not shown, since it can quote a test example.',
    fix: 'Make `metric`, `decode` and the baselines return a value for every input and gold the head can produce and start no promise they leave unhandled, check them on dev with `gpu-engine loop --fail`, then promote again.',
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
  SEAL_GENERATOR_FOUND: {
    why: 'The eval file declares `generate.test`. With that generator and `seed`, anyone who can read the eval file rebuilds the sealed test rows without the key, so level 3 guarantees nothing.',
    fix: 'Remove `test` from `defineDataset({ generate })`, or move the generator to a script outside the package, then seal or run `doctor` again. The test set it already wrote stays.',
  },
  SEAL_WORKFLOW_MISSING: {
    why: 'The package is sealed at level 3, but `.github/workflows/promote.yml` is missing or does not run `gpu-engine promote` and `gpu-engine promote --scan` with `GPU_ENGINE_TEST_KEY`, so nothing can promote it safely.',
    fix: 'Restore `.github/workflows/promote.yml` from the commit that sealed the test set. A workflow written before `promote --scan` existed: move it aside and run `promote --seal` on a fresh copy, or add the scan step before the commit step by hand.',
  },
  SEAL_HISTORY_PLAINTEXT: {
    why: 'The test set is sealed now, but git history still holds the plaintext test files, so anyone with a clone can read the rows from an old commit.',
    fix: 'Purge the plaintext files from every branch (`git filter-repo --invert-paths --path <file>`), force-push and replace every clone, or write a new test set that was never committed in plaintext and seal that. `docs/sealed-test-set.md` shows both.',
  },
  PROMOTE_SCAN_FAILED: {
    why: '`data.lock.json` at git `HEAD` (or in the working tree outside git) names no test file, so `promote --scan` has nothing to scan the committed files with. It changed nothing.',
    fix: 'Run `gpu-engine loop` so the data step records the test set in `data.lock.json`, commit the lock, then scan again.',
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
    fix: 'Install the `webgpu` package in the model package (`npm install --save-dev webgpu@^0.6.2`) and a Vulkan driver (on Linux, `apt-get install mesa-vulkan-drivers` for lavapipe).',
  },
  PARITY_DECODE_DIFFERS: {
    why: 'The WGSL and CPU outputs decode to different results on a fixture.',
    fix: 'If `PARITY_TOLERANCE_EXCEEDED` also appears, investigate it first. For a model without flag rows, run `gpu-engine inspect` on the fixture text and check the printed weights path against the one from parity. Look for nearly tied labels or a threshold in `eval.decode` that the outputs fall on opposite sides of. If those do not explain the difference, report the fixture, diagnostic and adapter name.',
  },
  PARITY_TOLERANCE_EXCEEDED: {
    why: 'Parity found trainer and CPU logits that are not bitwise identical, a non-finite CPU or WGSL logit, CPU and WGSL outputs of different lengths, or a CPU and WGSL logit difference above `parity.tolerance`.',
    fix: 'Check the fixture named in the message. Trainer and CPU logits should match exactly. For a finite CPU and WGSL difference, compare the reported error with the logits for that input using the promoted weights. Change `parity.tolerance` only if the measured error is acceptable for the model. Report unexplained differences, non-finite logits or different output lengths with the diagnostic and adapter name.',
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
    why: 'The package has promoted weights, or a report that records a retrieve table, but no packed file holds those weights or that table, so the build predates the promotion and would ship another model than the one measured.',
    fix: 'Run `npm run build` (`gpu-engine build`) after `gpu-engine promote` or a table change, then run doctor again.',
  },
  SHIP_FILE_NOT_ALLOWED: {
    why: 'The packed model package contains a file outside `ship.files`.',
    fix: 'Add the file to `files` in package.json only if it must ship, and list it in `ship.files`; otherwise exclude it.',
  },
  BUILD_SOURCE_UNSUPPORTED: {
    why: '`gpu-engine build` bundles static ES module syntax into one module that runs in browsers, and a bundled file uses something it cannot bundle: a dynamic `import()`, an import with attributes, a JSON file, a Node built-in, an absolute path, an import cycle, TypeScript syntax that has no erasable form, an export a `let` or `var` holds (the bundle reads it once), or a top-level `await` (each module runs inside a function); or the declarations it wrote for an exported type would not typecheck.',
    fix: 'Import with a static `import` from a relative path or an installed package, export data from a `.ts` file instead of JSON, export a `const` (or a function that returns the current value), move an `await` into an async function, keep Node-only code out of `src/index.ts` and what it imports, and export the types and symbols an exported type names.',
  },
  BUILD_IMPORT_UNRESOLVED: {
    why: 'A module that `src/index.ts` reaches imports a file that does not exist or a package that is not installed, or the package exports no ES module entry for that path.',
    fix: 'Check the path, with its `.ts` extension, or run `npm install`.',
  },
  BUILD_TYPES_FAILED: {
    why: '`gpu-engine build` writes `dist/index.d.mts` with the TypeScript checker, and TypeScript is not installed, the package has a type error, or an export is a kind the declarations cannot hold (a class, an enum or a namespace).',
    fix: 'Install TypeScript (`npm install --save-dev typescript`), fix what `npx tsc -p .` reports, and export functions, constants, interfaces and type aliases from `src/index.ts`.',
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
    why: 'The command is not one of `new`, `loop`, `promote`, `parity`, `inspect`, `doctor` or `build`.',
    fix: 'Run `gpu-engine --help` to see the commands.',
  },
  CLI_FLAG_INVALID: {
    why: 'A flag is unknown for this command, is missing its value, is given twice, would be ignored, or cannot be combined with another flag given, or a required argument is missing.',
    fix: 'Run `gpu-engine <command> --help` to see its arguments and flags.',
  },
} as const satisfies Record<string, DiagnosticText>

/** The full registry: the run-time codes, then the codes only the harness, the trainer and the CLI report. */
export const diagnostics = { ...runtimeDiagnostics, ...harnessDiagnostics }

export type DiagnosticCode = keyof typeof diagnostics

type HarnessCode = keyof typeof harnessDiagnostics

function isHarnessCode(code: DiagnosticCode): code is HarnessCode {
  return Object.hasOwn(harnessDiagnostics, code)
}

function harnessText(code: HarnessCode): DiagnosticText {
  return harnessDiagnostics[code]
}

/** Builds a diagnostic for `code` with its registered why and fix. `message` names files and counts, never examples. */
export function diagnostic(code: DiagnosticCode, message: string, location: DiagnosticLocation = {}): Diagnostic {
  const { why, fix } = isHarnessCode(code) ? harnessText(code) : runtimeDiagnostics[code]
  return { code, message, why, fix, ...location }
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
