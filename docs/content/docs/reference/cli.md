---
title: CLI
description: Reference for all seven gpu-engine CLI commands, their flags, arguments, outputs and exit codes.
navigation.order: 2
icon: i-lucide-terminal
---

The `gpu-engine` executable runs all seven CLI commands and requires Node 24 or later. Install it from npm as shown in [Quick start](/docs/start/quick-start).

## Command overview

| Command              | What it does                                                                                                      | Reads test set                                    |
| -------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `gpu-engine new`     | Scaffold a model package: model, eval, decode, entry, `AGENTS.md`, `SPEC.md` and CI                               | No                                                |
| `gpu-engine loop`    | Run data step, checks, training, dev table with baselines and oracle, gate and try log                            | No (digest only)                                  |
| `gpu-engine promote` | Score test, gate and write promoted model (`--verify` for CI, `--seal` for level 3, `--scan` for committed files) | Yes (`--verify`, `--seal`, `--scan`: digest only) |
| `gpu-engine parity`  | Compare trainer, CPU and WGSL on dev and edge fixtures; write `parity.json`                                       | No                                                |
| `gpu-engine inspect` | Print tokens, feature rows, raw output, decoded result, backend and reason                                        | No                                                |
| `gpu-engine doctor`  | Run every static check with code, why and fix                                                                     | No (digest only)                                  |
| `gpu-engine build`   | Bundle `dist/index.mjs`, `dist/index.d.mts`, and `src/table.ts` for `retrieve`                                    | No                                                |

## Help, `--dir` and error format

| Syntax                          | Behaviour                                                                                                                                                      |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu-engine --help` (`-h`)      | Print command list and exit 0. No arguments prints help to stderr and exits 1                                                                                  |
| `gpu-engine <command> --help`   | Print command usage and flags and exit 0                                                                                                                       |
| `gpu-engine --version` (`-v`)   | Print package version and exit 0                                                                                                                               |
| `--dir <path>`                  | Accepted by every command. Targets the model package folder, or parent folder for `new`. Defaults to the working directory                                     |
| `--flag value` / `--flag=value` | Value flags accept both forms. A next arg starting with `--` or equal to `-h` fails with `CLI_FLAG_INVALID`, so write `--log=--fail` instead of `--log --fail` |
| `--`                            | Treats every following argument as positional, as in `gpu-engine inspect -- "--help me"`                                                                       |

Unknown commands exit 1 with `CLI_COMMAND_UNKNOWN`. Unknown flags, missing values, invalid enum values, wrong positional counts, duplicate flags or disallowed combinations exit 1 with `CLI_FLAG_INVALID` and run nothing:

- `loop --set` without `--fail`
- `loop --fail` with `--log`, `--status` or `--regenerate`
- `loop --mark` with any flag except `--dir`
- `promote --verify` with `--seal` or `--key-out`
- `promote --scan` with `--verify`, `--seal` or `--key-out`
- `promote --key-out` without `--seal`

```txt
CLI_FLAG_INVALID: `loop` has no flag --bogus
  why: A flag is unknown for this command, is missing its value, is given twice, would be ignored, or cannot be combined with another flag given, or a required argument is missing.
  fix: Run `gpu-engine <command> --help` to see its arguments and flags.
```

See [Diagnostics](/docs/reference/diagnostics) for every CLI and harness code.

## `gpu-engine new`

```txt
gpu-engine new <name> --head tag|pooled|retrieve [--dir <path>]
```

Scaffolds `<dir>/<name>` from `templates/`: `<name>.model.ts`, `<name>.eval.ts`, `src/decode.ts`, `src/index.ts`, `src/weights.ts`, `AGENTS.md`, `SPEC.md`, `.github/workflows/ci.yml`, `package.json`, `tsconfig.json` and `.gitignore`. With `--head retrieve`, it also writes `data/table.jsonl` and `src/table.ts`.

It writes no data files. Starter generators run on the first `loop`, training three seeds in a few seconds, beating the rule baseline on dev and leaving room to tune.

`package.json` is `private`, has no `dependencies`, packs only `dist`, exports `dist/index.mjs` with `types: ./dist/index.d.mts`, lists `gpu-engine`, `typescript` and `@types/node` in `devDependencies`, and defines `build` (`gpu-engine build`), `typecheck` (`tsc -p .`), `doctor`, `loop`, `promote`, `verify` (`gpu-engine promote --verify`) and `parity`. It prints the next steps: `cd`, `npm install`, `npx gpu-engine doctor` and `npx gpu-engine loop --log "starter"`.

| Argument / flag | Meaning                                                                                                                       |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `<name>`        | Required name matching `^[a-z][a-z0-9-]{0,63}$` (`NEW_NAME_INVALID`). Refuses non-empty target folders (`NEW_TARGET_EXISTS`). |
| `--head <kind>` | Required: `tag`, `pooled` or `retrieve`.                                                                                      |

## `gpu-engine loop`

```txt
gpu-engine loop [--log "<idea>"] [--status kept|dropped] [--regenerate train|dev|train,dev] [--dir <path>]
gpu-engine loop --fail [--set <name>] [--dir <path>]
gpu-engine loop --mark kept|dropped [--dir <path>]
```

Runs the level 1 scan and data step, trains every seed with one progress line per seed, scores `data/dev/` with baselines and oracle, evaluates dev gate lines, writes `.gpu-engine/candidate.bin` and checkpoints, and appends one row to `tries.jsonl`. It exits 0 if all gate lines pass and 1 otherwise. It never reads `data/test/`. See [Train and tune](/docs/build/train-and-tune).

| Flag                  | Meaning                                                                                                                                                                                                                                                                     |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--log <idea>`        | Note recorded in `tries.jsonl`.                                                                                                                                                                                                                                             |
| `--status <status>`   | Mark try `kept` or `dropped`; defaults to `null`.                                                                                                                                                                                                                           |
| `--regenerate <sets>` | `train`, `dev` or `train,dev`: rewrite each named set from its generator, drop its lock entry and run the try. Accepts generator edits that otherwise fail with `DATA_GENERATOR_CHANGED`. Never touches `test`; `test` or an ungenerated set fails with `CLI_FLAG_INVALID`. |
| `--fail`              | List dev misses only. Trains nothing and appends no try.                                                                                                                                                                                                                    |
| `--set <name>`        | With `--fail`, show one dev set.                                                                                                                                                                                                                                            |
| `--mark <status>`     | Train nothing. Sets a `null` status on the last row of `tries.jsonl` to `kept` or `dropped` once. Accepts only `--dir`; exits 1 with `CLI_FLAG_INVALID` if no try exists or the last try already has a status.                                                              |

## `gpu-engine promote`

```txt
gpu-engine promote [--dir <path>]
gpu-engine promote --verify [--dir <path>]
gpu-engine promote --seal [--key-out <path>] [--dir <path>]
gpu-engine promote --scan [--dir <path>]
```

Promotes the candidate, verifies a promotion in CI, seals the test set at level 3 or scans committed promotion files. See [Evaluate and promote](/docs/build/evaluate-and-promote) for the sealed test set invariants.

| Flag               | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| _(none)_           | Only command that reads `data/test/`. At level 3 requires `CI=true` (`PROMOTE_OUTSIDE_CI`) and 64-hex `GPU_ENGINE_TEST_KEY` (`SEAL_KEY_MISSING`, `SEAL_KEY_INVALID`). Checks candidate freshness, dev scores, dev floors, budgets and data hashes before any read so failures read nothing. Logs the counted read in `reads.jsonl`, scores test while muting `console`, stdout, stderr, `process._rawDebug` and `node:fs` writes to descriptors 1 and 2 (deferred output and unhandled errors included), checks all gate lines, screens outgoing text for test inputs, writes `weights/<name>.bin`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md` and `RESULTS.md`, then scans and repairs committed files. |
| `--verify`         | CI gate. Reads no test data and needs no level 3 key. Checks level 1 scan, `report.json`, locked hashes (or sealed `plaintext` hashes for pre-seal reports), weights, fresh dev scores, `gate.json`, budgets, dev floors, `reads.jsonl` count and byte-identical generated files.                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `--seal`           | Encrypts the test set for level 3, once per package. Refuses while `generate.test` is declared (`SEAL_GENERATOR_FOUND`). Runs the data step, writes a 256-bit hex key outside the working tree with mode `0600` (never printed), encrypts each test file with AES-256-GCM to `.enc`, updates `data.lock.json` and `gate.json`, writes `.github/workflows/promote.yml` and deletes plaintext test files.                                                                                                                                                                                                                                                                                                                     |
| `--scan`           | Scans committed promotion files (`weights/`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md`, `RESULTS.md`, `reads.jsonl`, `tries.jsonl`) for test inputs and repairs them in a separate process without importing model or eval code. Needs `CI` and the key at level 3, logs one `digest` row, refuses with `PROMOTE_SCAN_FAILED` if the lock names no test file, and exits 0 when clean, 3 after a repair or reset, or 1 on refusal.                                                                                                                                                                                                                                                                       |
| `--key-out <path>` | With `--seal`, key output path resolved against the package folder. Defaults to `~/.gpu-engine/keys/<model name>.key`, outside the working tree.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |

## `gpu-engine parity`

```txt
gpu-engine parity [--dir <path>]
```

Compares promoted `weights/<name>.bin`, verified against `report.json`, across trainer `forward`, CPU and WGSL on every dev input plus four edge inputs: empty text, 1 token, `input.max` tokens and `input.max + 3` tokens. For `retrieve`, it compares scores against `eval.table`. It never reads `data/test/`.

Needs `webgpu@^0.6.2` in the model package (`npm install --save-dev webgpu@^0.6.2`) and a Vulkan driver, else `PARITY_ADAPTER_MISSING`. On pass, it writes `parity.json` (preserving bytes if only `date` or a legacy `realBrowser` field would change) and regenerates `MODEL_CARD.md`. It exits 1 on `PARITY_DECODE_DIFFERS`, `PARITY_TOLERANCE_EXCEEDED` or `PARITY_ADAPTER_MISSING`. See [Parity and ship](/docs/build/parity-and-ship).

## `gpu-engine inspect`

```txt
gpu-engine inspect "<text>" [--dir <path>]
```

Runs one required `<text>` string with all flags off and prints ten sections in order:

| Section          | Output                                                                        |
| ---------------- | ----------------------------------------------------------------------------- |
| `input`          | Quoted text, noting all flags are off                                         |
| `tokens`         | Tokens with UTF-16 offsets and count cut after `input.max`                    |
| `feature rows`   | Feature rows per kept token in definition order, `-` for empty slots          |
| `weights`        | Weights path and byte size, promoted or candidate, plus any `note:` line      |
| `definition`     | Weights definition hash, plus the model file's hash if different              |
| `raw output`     | Forward-pass logits, or table scores for `retrieve`                           |
| `head output`    | Raw head output JSON                                                          |
| `decoded result` | `eval.decode(output, text)`, or head output with a note if no `decode` exists |
| `backend`        | Backend that ran                                                              |
| `reason`         | Reason that chose it                                                          |

`inspect` picks weights matching the current model file: last `loop` candidate first, else `weights/<name>.bin`. If neither matches, it runs the candidate (else promoted) and exits 1 with `WEIGHTS_DEFINITION_MISMATCH`. If neither exists, it prints tokens and feature rows and exits 1 with `PROMOTE_CANDIDATE_MISSING`. It loads with `backend: 'auto'` and `definition`, opens only `eval.table` for `retrieve`, takes no digest and writes nothing to `reads.jsonl`.

## `gpu-engine doctor`

```txt
gpu-engine doctor [--dir <path>]
```

Runs every static check without training, reading test data, writing data or lock files, running generators or calling package callbacks (`metric`, `decode`, `baselines`, `generate`). It appends only a `digest` row to `reads.jsonl` and exits 0 if clean, 1 on any finding.

| Check          | Details and codes                                                                                                                                                                                                                                                                                                              |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Model and eval | Loads `*.model.ts` and `*.eval.ts`, runs `DEFINE_*` (`PROJECT_FILE_MISSING`, `PROJECT_FILE_AMBIGUOUS`, `PROJECT_EXPORT_INVALID`, `PROJECT_IMPORT_FAILED`). Commands reading broken `tries.jsonl` or `.gpu-engine/candidate.json` report `PROJECT_STATE_INVALID`.                                                               |
| Level 1 scan   | Flags stray `data/test` references (`DATA_TEST_READ`).                                                                                                                                                                                                                                                                         |
| Data checks    | Section 7 checks with a test digest (`DATA_*`). Empty generated folders and unlocked sets print notes.                                                                                                                                                                                                                         |
| Gate file      | Parses `gate.json` if present (`GATE_FILE_INVALID`).                                                                                                                                                                                                                                                                           |
| Weight budget  | Checks `weights/<name>.bin` against `budgets.brotliBytes` (`BUDGET_BYTES_EXCEEDED`).                                                                                                                                                                                                                                           |
| Report         | When `report.json` exists or `gate.json` has a promotion, checks weights, `data.lock.json`, `gate.json`, `reads.jsonl` and generated files (`VERIFY_*`, `DATA_HASH_CHANGED`). A changed model file prints a note saying `promote --verify` fails with `WEIGHTS_DEFINITION_MISMATCH` until promoted, and skips `MODEL_CARD.md`. |
| Ship checks    | Runs `SHIP_*` when `dist/` exists; prints a note if `dist/` or `eval.ship` is absent ([Parity and ship](/docs/build/parity-and-ship)).                                                                                                                                                                                         |
| Level 3        | At level 3, checks no plaintext test files (`SEAL_PLAINTEXT_FOUND`), sealed lock (`SEAL_LOCK_INVALID`), promote workflow naming `GPU_ENGINE_TEST_KEY`, `gpu-engine promote` and `gpu-engine promote --scan` (`SEAL_WORKFLOW_MISSING`), and no `generate.test` (`SEAL_GENERATOR_FOUND`).                                        |

## `gpu-engine build`

```txt
gpu-engine build [--dir <path>]
```

Builds the shipped package, run by `npm run build`. It never reads `data/test/`.

1. For `retrieve`, writes `src/table.ts` from `eval.table` (`DATA_ROW_INVALID` on bad rows, `DATA_SET_MISSING` if missing).
2. Bundles `src/index.ts`, the `gpu-engine` runtime (minified when packed) and weights into `dist/index.mjs`, a zero-import ES module starting with a `/*! ... */` MIT notices comment. Reads imports with a tokenizer so comments, strings and templates stay untouched. A `tag` or `pooled` package ships without the code only a `retrieve` head runs, so `retrieve` weights loaded through it return `RUN_HEAD_MISSING`.
3. Emits `dist/index.d.mts` with declarations for every export and used type so apps typecheck with `strict` and `skipLibCheck: false`.

It prints each file's bytes and Brotli bytes and exits 1 before writing `dist/` on:

| Code                       | When                                                                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BUILD_SOURCE_UNSUPPORTED` | Dynamic `import()`, import attributes, JSON import, Node built-in, absolute path, cycle, exported `let`/`var`, top-level `await`, or uncheckable declarations |
| `BUILD_IMPORT_UNRESOLVED`  | Missing file or package                                                                                                                                       |
| `BUILD_TYPES_FAILED`       | No TypeScript, type error or undeclarable export                                                                                                              |
