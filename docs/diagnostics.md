# Diagnostics

Every code gpu-engine reports, with why it happens and how to fix it. Generated from `src/errors.ts`, which adds the harness codes to the run-time codes in `src/runtime-errors.ts`, by `pnpm docs:diagnostics`; do not edit by hand. `gpu-engine doctor` prints the same why and fix under each finding. Messages name files and counts, never examples.

## Definition, thrown by `defineModel` and `defineEval`

### DEFINE_NET_ORDER

Why: `net` must start with exactly one `embed` layer, and `embed` may not appear anywhere else.

Fix: Put one `layers.embed({ size })` first in `net` and remove any other `embed` layer.

### DEFINE_LAYER_SHAPE

Why: A layer has a size, tap count or activation it cannot run with.

Fix: Use positive integer sizes, an odd `taps` of at least 1, and an activation from `relu`, `tanh` or `none`.

### DEFINE_FEATURE_ROW

Why: The token input cannot be featurized: it is not `features.tokens(...)`, `max` or `buckets` is not a positive integer, `k` is outside 1 to `buckets`, `rows` is empty or has an unknown kind, a flag name is empty, or a shape row or a flag name repeats.

Fix: Give `features.tokens` a positive integer `max` and at least one row, keep `k` between 1 and `buckets`, use one `features.shape()` and distinct non-empty flag names.

### DEFINE_HEAD_LABELS

Why: The head cannot be built from its labels: fewer than two labels, a duplicate label, or both or neither of `labels` and `outputs`.

Fix: Give the head two or more distinct `labels`, or for a pooled values head only `outputs`.

### DEFINE_QUANT_INVALID

Why: `quant` is not int6 quantization with `qatFrom` a finite share of the run from 0 to 1.

Fix: Write `quant: int6({ qatFrom })` with `qatFrom` from 0 to 1, such as 0.7, or leave `quant` out for float32 weights.

### DEFINE_NAME_INVALID

Why: The model name names the weights file, `weights/<name>.bin`, and the package, so it must be a lowercase name that cannot leave the `weights/` folder.

Fix: Use lowercase letters, digits and `-`, starting with a letter, at most 64 characters, such as `unit-phrases`.

### DEFINE_BUDGET_EXCEEDED

Why: The layers already exceed a budget before any training: multiply-adds per token, or a packed int6 size that cannot fit the Brotli budget.

Fix: Shrink a layer (embed size, scan size, dense size, hash buckets) or raise the budget in `budgets`.

### DEFINE_BUDGET_INVALID

Why: A budget is not a positive integer, so no size or multiply-add count can be compared against it.

Fix: Give `budgets.brotliBytes` and `budgets.macsPerToken` positive integers, such as `{ brotliBytes: 5_000, macsPerToken: 3_200 }`.

### DEFINE_DATA_INVALID

Why: `data` cannot generate or check the sets: `seed` is not a safe integer, a `minSize` count is not a positive integer, or a `generate` entry is not a function.

Fix: Write `defineDataset({ seed: 1, minSize: { train, dev, test } })` with positive integer counts, and give `generate` only functions `(random) => examples`.

### DEFINE_TRAIN_INVALID

Why: `train` cannot run: `seeds` is empty, repeats a seed or holds a non-integer, `epochs` or `batch` is not a positive integer, `learningRate` or `budgetSeconds` is not a finite number above 0, `warmup` is outside 0 up to 1, or `negatives` is not a positive integer (a retrieve head needs it).

Fix: Write every option out, such as `{ seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 }`, and add `negatives: 8` for a retrieve head.

### DEFINE_GATE_INVALID

Why: `gate` cannot compare scores: `floors` is not `promoted`, or `noise` is not a finite number of at least 0.

Fix: Write `gate: { floors: 'promoted', noise }` with `noise` at or above the measured seed spread, such as 0.05.

### DEFINE_PARITY_INVALID

Why: `parity` is not an object, or its `tolerance` is not a finite number of at least 0, so no logit difference can be compared with it.

Fix: Write `parity: { tolerance: 1e-3 }`, and raise it only with a measured reason.

### DEFINE_SHIP_INVALID

Why: `ship` is present, and `brotliBytes` is not a positive integer or `files` is not a non-empty list of paths.

Fix: Write `ship: { brotliBytes: 40_000, files: ['dist/index.mjs'] }`, or leave `ship` out.

### DEFINE_EVAL_INVALID

Why: The eval cannot score: `metric` is not a function, `decode` is not a function, or `baselines` is not an object of functions.

Fix: Give `metric: (pred, gold) => number`, an optional `decode: (raw, input) => result`, and `baselines` as named functions `(input) => result` (`{}` for none).

### DEFINE_SET_FOLDER

Why: Each set must live in its own folder: train in `data/train/`, dev in `data/dev/`, test in `data/test/`, each path written plainly, without `.` or `..` segments. The retrieve table lives inside the package, outside those folders.

Fix: Move the files and point `sets` at `data/train/*.jsonl`, `data/dev/*.jsonl` and `sealed('data/test/*.jsonl')`.

### DEFINE_EVAL_MODEL

Why: `defineEval` takes the model definition first, so it can type the decode, the baselines and the metric from the head, and the eval definition second.

Fix: Import the model file's default export in the eval file and write `export default defineEval(model, { ... })`.

## Weights file

### WEIGHTS_FORMAT_INVALID

Why: The bytes are not a gpu-engine weights file: the magic, a length or a tensor record is wrong.

Fix: Load the `weights/<name>.bin` file written by `gpu-engine promote`, or re-export it with the byte layout in SPEC.md section 5.

### WEIGHTS_VERSION_UNSUPPORTED

Why: The weights file uses a format version this runtime does not read.

Fix: Upgrade gpu-engine, or re-export the weights with the format version this runtime reads.

### WEIGHTS_DEFINITION_MISMATCH

Why: The definition hash or a tensor shape in the file does not match the definition the file carries.

Fix: Load weights trained from this definition. In a model package a changed model file is expected while tuning: run `gpu-engine loop` to train a candidate from it, and promote once when the tuning is done, not after every try.

## Runtime, returned by `run`

### RUN_BACKEND_UNAVAILABLE

Why: The requested backend cannot run here: WebGPU is missing or no adapter was found.

Fix: Use `backend: 'auto'` or `'cpu'`, or pass a WebGPU entry point as `gpu` (in Node, the `webgpu` package).

### RUN_GPU_FAILED

Why: The GPU device was lost or reported a validation error while running the model.

Fix: Retry with `backend: 'cpu'`, and run `gpu-engine parity` to check the WGSL output.

### RUN_INPUT_INVALID

Why: The input is not a string or a `{ text, flags }` object, a flag list does not have one entry per token, or `limit` is not a positive integer or was passed to a model without a `retrieve` head.

Fix: Pass a string, or `{ text, flags }` where each flag array has one boolean per token of `text`. Pass `limit` as a positive integer, and only to a `retrieve` model.

### RUN_OUTPUT_NONFINITE

Why: The model produced a logit or a score that is not a finite number, so decoding it would give a label chosen by accident or `Infinity`.

Fix: Check the weights file with `gpu-engine parity`; weights this large overflow float32, so retrain with a lower `train.learningRate`.

### RUN_FAILED

Why: The model loaded, but running it failed for a reason no other run code covers, such as an op that throws.

Fix: Run `gpu-engine inspect "<text>"` on the same input to see which step fails, and report it with the weights file.

### RUN_MODEL_DESTROYED

Why: The model was destroyed with `model.destroy()`, which freed its GPU buffers (and the device, if the model opened it), so it cannot run again.

Fix: Call `destroy()` only when the model is no longer needed, or load the weights again with `loadModel`.

### RUN_TABLE_MISSING

Why: A retrieve model needs a table of rows to score the input against.

Fix: Pass `table` to `loadModel`: the `{ id, text }` rows the model ranks.

## Loading a model package

### PROJECT_FILE_MISSING

Why: The folder has no `*.model.ts` or no `*.eval.ts` file.

Fix: Run the command in the model package folder, pass `--dir <path>`, or create the file with `gpu-engine new`.

### PROJECT_FILE_AMBIGUOUS

Why: The folder has more than one `*.model.ts` or more than one `*.eval.ts` file.

Fix: Keep one model file and one eval file per package, or pass `--dir` to the package you mean.

### PROJECT_EXPORT_INVALID

Why: The model or eval file does not default-export the result of `defineModel` or `defineEval`.

Fix: Write `export default defineModel({ ... })` in the model file and `export default defineEval(model, { ... })` in the eval file.

### PROJECT_IMPORT_FAILED

Why: The model or eval file threw while it was imported: a syntax error, a missing import, or code at the top level that fails.

Fix: Run `node <file>` to see the full error, fix the file, then run the command again.

### PROJECT_STATE_INVALID

Why: A file the harness keeps for itself, `tries.jsonl` or `.gpu-engine/candidate.json`, does not parse or has another shape: a line a killed `loop` left half-written, a hand edit, or a file written by an older version. A `candidate.json` whose `weights` hash is not that of `candidate.bin` belongs to other weights.

Fix: For `tries.jsonl`, restore it from git or delete the broken line; the harness only appends to it. For `.gpu-engine/candidate.json`, run `gpu-engine loop` to write a fresh candidate.

## Data and the sealed test set

### DATA_ROW_INVALID

Why: A data row is not valid JSON or does not have the `{ input, gold }` shape the head needs.

Fix: Write one JSON object per line with `input` (text or `{ text, flags }`) and `gold` in the shape of the head.

### DATA_LABEL_UNKNOWN

Why: A gold label is not one of the head labels.

Fix: Fix the label in the data, or add it to the head `labels` in the model file.

### DATA_SET_MISSING

Why: One of the train, dev or test sets has no files.

Fix: Add JSONL files to the set folder, or declare a generator in `defineDataset` and run `gpu-engine loop` to write them.

### DATA_SET_TOO_SMALL

Why: A set has fewer examples than `minSize` asks for.

Fix: Add examples or raise the generator count. Lower `minSize` only when the smaller set still measures the model.

### DATA_SPLIT_OVERLAP

Why: The same example, after normalising case and whitespace, appears in two sets, so a score there measures memory.

Fix: Remove the shared examples from one of the sets. Change the test set only by hand, then delete its lock entry and rerun.

### DATA_GROUP_SHARED

Why: A declared group appears in more than one set, so the split does not test anything new.

Fix: Move every example of the group into one set.

### DATA_VOCAB_SHARED

Why: A declared vocabulary word appears in more than one set, so the model can pass by memorising words.

Fix: Split the vocabulary so each word belongs to one set, or drop the word from the `vocab` field of those rows when sharing it is intended.

### DATA_HASH_CHANGED

Why: A data file no longer matches the hash recorded in `data.lock.json`.

Fix: Restore the file. If the change is intended, delete that set from `data.lock.json` by hand and rerun to record the new hash.

### DATA_GENERATOR_CHANGED

Why: A train or dev generator no longer writes the file it wrote before. Generators only run into an empty folder, so without this check `loop` would keep training on the old rows and ignore the edit.

Fix: Run `gpu-engine loop --regenerate train` (or `dev`, or `train,dev`) to rewrite the file and its lock entry, or undo the generator change. The test set is never regenerated.

### DATA_TEST_READ

Why: Something other than `promote` read or referenced the sealed test set.

Fix: Remove the reference. Only the `sealed('data/test/...')` call in the eval file may name the test folder, and only `gpu-engine promote` reads it.

### DATA_TEST_PRINTED

Why: A test example or a test-only field was about to be printed or written to a file, or the package code wrote one into a file the promote workflow commits.

Fix: Report test results as per-set aggregates only. Tries rows hold dev scores only. Never print or write from `metric`, `decode` or a baseline.

## Training, in `gpu-engine loop`

### TRAIN_DIVERGED

Why: Every checkpoint of a seed holds a weight that is not finite, or scores a dev loss that is not finite: the loss stopped being finite and training never recovered, so there are no weights to keep.

Fix: Lower `train.learningRate` or raise `train.warmup`, then run `gpu-engine loop` again.

## Budgets

### BUDGET_BYTES_EXCEEDED

Why: The Brotli-compressed weights are larger than `budgets.brotliBytes`.

Fix: Shrink the model (hash buckets, layer sizes) or raise the budget.

## Gate

### GATE_FLOOR_FAILED

Why: A set scored below the last promoted score minus the gate noise.

Fix: Keep tuning on dev with `gpu-engine loop` until every set is back above its floor.

### GATE_FILE_INVALID

Why: `gate.json` is not `{ level, promoted }` with `promoted` null or a promoted entry with dev and test scores.

Fix: Restore `gate.json` from history. Only `gpu-engine promote` and `promote --seal` write it.

## Promote

### PROMOTE_CANDIDATE_MISSING

Why: There is no candidate to promote.

Fix: Run `gpu-engine loop` first. It writes the candidate that `promote` scores.

### PROMOTE_CANDIDATE_STALE

Why: The model definition or the data changed after the candidate was trained.

Fix: Run `gpu-engine loop` to train a fresh candidate, then promote.

### PROMOTE_SCORE_FAILED

Why: `metric`, `decode` or a baseline threw while `promote` scored a test set, or the package code raised an unhandled promise rejection or an uncaught exception after the read. Its message is not shown, since it can quote a test example.

Fix: Make `metric`, `decode` and the baselines return a value for every input and gold the head can produce and start no promise they leave unhandled, check them on dev with `gpu-engine loop --fail`, then promote again.

### PROMOTE_OUTSIDE_CI

Why: The test set is sealed at level 3, so `promote` only runs in CI.

Fix: Run the `promote` workflow in CI. It holds the key in the `GPU_ENGINE_TEST_KEY` secret.

### PROMOTE_SCAN_FAILED

Why: `data.lock.json` at git `HEAD` (or in the working tree outside git) names no test file, so `promote --scan` has nothing to scan the committed files with. It changed nothing.

Fix: Run `gpu-engine loop` so the data step records the test set in `data.lock.json`, commit the lock, then scan again.

## Level 3 sealing

### SEAL_KEY_MISSING

Why: The test set is encrypted and no key was given.

Fix: Set `GPU_ENGINE_TEST_KEY` in the CI secret store. The key never goes into the repository.

### SEAL_KEY_INVALID

Why: The key is not 64 hex characters, or it does not decrypt the sealed test set.

Fix: Set `GPU_ENGINE_TEST_KEY` to the key written by `gpu-engine promote --seal`.

### SEAL_REFUSED

Why: `promote --seal` cannot seal this package: it is already at level 3, a sealed file or `.github/workflows/promote.yml` already exists, or the key path is inside the working tree or names a file that exists.

Fix: Seal once per package. Pass `--key-out` with a new file outside the repository, and move an existing promote workflow aside first.

### SEAL_PLAINTEXT_FOUND

Why: The package is sealed at level 3, but a plaintext test file is in the test folder, where any agent can read it.

Fix: Delete the plaintext file. The sealed `.enc` file beside it holds the test set, and only the promote workflow in CI decrypts it.

### SEAL_LOCK_INVALID

Why: The test entry of `data.lock.json` does not describe the sealed files: it is missing, names a file that is not sealed, or lacks a `plaintext` hash. A sealed set cannot be fingerprinted again without the key.

Fix: Restore `data.lock.json` and the `.enc` files from the commit that sealed them.

### SEAL_GENERATOR_FOUND

Why: The eval file declares `generate.test`. With that generator and `seed`, anyone who can read the eval file rebuilds the sealed test rows without the key, so level 3 guarantees nothing.

Fix: Remove `test` from `defineDataset({ generate })`, or move the generator to a script outside the package, then seal or run `doctor` again. The test set it already wrote stays.

### SEAL_WORKFLOW_MISSING

Why: The package is sealed at level 3, but `.github/workflows/promote.yml` is missing or does not run `gpu-engine promote` and `gpu-engine promote --scan` with `GPU_ENGINE_TEST_KEY`, so nothing can promote it safely.

Fix: Restore `.github/workflows/promote.yml` from the commit that sealed the test set. A workflow written before `promote --scan` existed: move it aside and run `promote --seal` on a fresh copy, or add the scan step before the commit step by hand.

### SEAL_HISTORY_PLAINTEXT

Why: The test set is sealed now, but git history still holds the plaintext test files, so anyone with a clone can read the rows from an old commit.

Fix: Purge the plaintext files from every branch (`git filter-repo --invert-paths --path <file>`), force-push and replace every clone, or write a new test set that was never committed in plaintext and seal that. `docs/sealed-test-set.md` shows both.

## `promote --verify`

### VERIFY_SCORE_CHANGED

Why: Re-scoring the committed weights on dev does not give the scores in `report.json`.

Fix: Run `gpu-engine promote` again to write a report for these weights. Never edit `report.json` by hand.

### VERIFY_WEIGHTS_CHANGED

Why: The committed weights do not match the hash in `report.json`.

Fix: Restore the promoted weights, or run `gpu-engine promote` again.

### VERIFY_FILE_STALE

Why: A generated file (`MODEL_CARD.md`, `RESULTS.md`, `src/weights.ts`) does not match what the report regenerates.

Fix: Run `gpu-engine promote` again. Never edit generated files by hand.

### VERIFY_READS_MISSING

Why: `reads.jsonl` has fewer test reads than the report counts.

Fix: Restore `reads.jsonl` from history. The read log is append-only.

### VERIFY_REPORT_INVALID

Why: `report.json` is missing or is not the report `gpu-engine promote` writes.

Fix: Run `gpu-engine promote` to write it, or restore it from history. Never edit `report.json` by hand.

## Parity

### PARITY_ADAPTER_MISSING

Why: No WebGPU adapter was found, so the WGSL output cannot be compared.

Fix: Install the `webgpu` package in the model package (`npm install --save-dev webgpu@^0.6.2`) and a Vulkan driver (on Linux, `apt-get install mesa-vulkan-drivers` for lavapipe).

### PARITY_DECODE_DIFFERS

Why: The WGSL and CPU outputs decode to different results on a fixture.

Fix: If `PARITY_TOLERANCE_EXCEEDED` also appears, investigate it first. For a model without flag rows, run `gpu-engine inspect` on the fixture text and check the printed weights path against the one from parity. Look for nearly tied labels or a threshold in `eval.decode` that the outputs fall on opposite sides of. If those do not explain the difference, report the fixture, diagnostic and adapter name.

### PARITY_TOLERANCE_EXCEEDED

Why: Parity found trainer and CPU logits that are not bitwise identical, a non-finite CPU or WGSL logit, CPU and WGSL outputs of different lengths, or a CPU and WGSL logit difference above `parity.tolerance`.

Fix: Check the fixture named in the message. Trainer and CPU logits should match exactly. For a finite CPU and WGSL difference, compare the reported error with the logits for that input using the promoted weights. Change `parity.tolerance` only if the measured error is acceptable for the model. Report unexplained differences, non-finite logits or different output lengths with the diagnostic and adapter name.

## Ship checks

### SHIP_SIZE_EXCEEDED

Why: The built model package, with its weights, is larger than `ship.brotliBytes` after Brotli.

Fix: Shrink the model or the decode code, or raise `ship.brotliBytes`.

### SHIP_PACKAGE_INVALID

Why: The ship checks read what the package ships from `package.json` and `npm pack --dry-run --json`, and one of them is missing, does not parse or failed.

Fix: Run doctor in the model package folder, fix `package.json` until `npm pack --dry-run` lists its files, and check that `npm` is on the PATH.

### SHIP_DEPENDENCY_FOUND

Why: The model package declares a runtime dependency (`dependencies`, `peerDependencies`, `optionalDependencies` or `bundleDependencies`), or a shipped script imports another module. The shipped model must have zero runtime dependencies.

Fix: Move the package to `devDependencies` and bundle what the model needs into the build with `npm run build`.

### SHIP_BUILD_STALE

Why: The package has promoted weights, or a report that records a retrieve table, but no packed file holds those weights or that table, so the build predates the promotion and would ship another model than the one measured.

Fix: Run `npm run build` (`gpu-engine build`) after `gpu-engine promote` or a table change, then run doctor again.

### SHIP_FILE_NOT_ALLOWED

Why: The packed model package contains a file outside `ship.files`.

Fix: Add the file to `files` in package.json only if it must ship, and list it in `ship.files`; otherwise exclude it.

## Build, `gpu-engine build`

### BUILD_SOURCE_UNSUPPORTED

Why: `gpu-engine build` bundles static ES module syntax into one module that runs in browsers, and a bundled file uses something it cannot bundle: a dynamic `import()`, an import with attributes, a JSON file, a Node built-in, an absolute path, an import cycle, TypeScript syntax that has no erasable form, an export a `let` or `var` holds (the bundle reads it once), or a top-level `await` (each module runs inside a function); or the declarations it wrote for an exported type would not typecheck.

Fix: Import with a static `import` from a relative path or an installed package, export data from a `.ts` file instead of JSON, export a `const` (or a function that returns the current value), move an `await` into an async function, keep Node-only code out of `src/index.ts` and what it imports, and export the types and symbols an exported type names.

### BUILD_IMPORT_UNRESOLVED

Why: A module that `src/index.ts` reaches imports a file that does not exist or a package that is not installed, or the package exports no ES module entry for that path.

Fix: Check the path, with its `.ts` extension, or run `npm install`.

### BUILD_TYPES_FAILED

Why: `gpu-engine build` writes `dist/index.d.mts` with the TypeScript checker, and TypeScript is not installed, the package has a type error, or an export is a kind the declarations cannot hold (a class, an enum or a namespace).

Fix: Install TypeScript (`npm install --save-dev typescript`), fix what `npx tsc -p .` reports, and export functions, constants, interfaces and type aliases from `src/index.ts`.

## Scaffolding, `gpu-engine new`

### NEW_NAME_INVALID

Why: The model name becomes the package name, the file names and the weights file name, so it must be a lowercase npm package name without a scope.

Fix: Use lowercase letters, digits and `-`, starting with a letter, at most 64 characters, such as `unit-phrases`.

### NEW_TARGET_EXISTS

Why: `gpu-engine new` writes a fresh package and never overwrites a file, and the target folder already holds files.

Fix: Pick another name, pass `--dir` to create the package somewhere else, or remove the folder first.

## Command line

### CLI_COMMAND_UNKNOWN

Why: The command is not one of `new`, `loop`, `promote`, `parity`, `inspect`, `doctor` or `build`.

Fix: Run `gpu-engine --help` to see the commands.

### CLI_FLAG_INVALID

Why: A flag is unknown for this command, is missing its value, is given twice, would be ignored, or cannot be combined with another flag given, or a required argument is missing.

Fix: Run `gpu-engine <command> --help` to see its arguments and flags.
