# CLI

`gpu-engine <command> [arguments]`. Seven commands. Every command but `new` runs in a model package: the working directory, or the folder `--dir` names. `gpu-engine --help` lists the commands, `gpu-engine <command> --help` the flags of one, and `gpu-engine --version` (or `-v`) prints the version.

Exit codes: 0 when the command did what it says, 1 on any finding or failure. Every failure prints its diagnostic code with a why and a fix ([diagnostics.md](./diagnostics.md)). An unknown command is `CLI_COMMAND_UNKNOWN`; an unknown flag, a missing value, a missing argument, a flag given twice, or a flag the command would ignore or cannot combine is `CLI_FLAG_INVALID`, and nothing runs. Flags take their value as the next argument or after `=`, such as `--head=tag`. A next argument that is itself a flag (it starts with `--`, or is `-h`) is `CLI_FLAG_INVALID`, so `loop --log --fail` stops instead of logging `--fail` as the idea; write `--log=--fail` for that text. Every argument after a lone `--` is a positional, so `gpu-engine inspect -- "--help me"` inspects that text.

| Command            | Reads the test set | Writes                                                                                                                                                                                                      |
| ------------------ | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `new`              | no                 | a new package folder                                                                                                                                                                                        |
| `loop`             | no (digest only)   | missing data sets (`--regenerate`: the named train or dev files), `data.lock.json` entries, `.gpu-engine/`, one `tries.jsonl` row, the digest row in `reads.jsonl`                                          |
| `loop --fail`      | no (digest only)   | what the data step writes, the digest row in `reads.jsonl`; no try                                                                                                                                          |
| `loop --mark`      | no                 | the `status` of the last row of `tries.jsonl`                                                                                                                                                               |
| `promote`          | yes, once, counted | the digest row in `reads.jsonl`, and the `examples` row unless a dev, budget or data gate line failed first; on a pass weights, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md`, `RESULTS.md` |
| `promote --verify` | no (digest only)   | nothing but the digest row in `reads.jsonl`                                                                                                                                                                 |
| `promote --seal`   | no (digest only)   | sealed test files, the key file outside the tree, lock, `gate.json`, a promote workflow, two digest rows in `reads.jsonl`                                                                                   |
| `promote --scan`   | no (digest only)   | the files the promote workflow commits, repaired when they hold a test input; one digest row in `reads.jsonl`                                                                                               |
| `parity`           | no                 | `parity.json`, `MODEL_CARD.md`                                                                                                                                                                              |
| `inspect`          | no                 | nothing                                                                                                                                                                                                     |
| `doctor`           | no (digest only)   | nothing but the digest row in `reads.jsonl`                                                                                                                                                                 |
| `build`            | no                 | `dist/index.mjs`, `dist/index.d.mts`, and `src/table.ts` for a `retrieve` head                                                                                                                              |

A digest returns hashes, counts and fingerprints of the test set, never its text ([sealed-test-set.md](./sealed-test-set.md)).

## new

```sh
gpu-engine new <name> --head tag|pooled|retrieve [--dir <path>]
```

Writes a model package into `<dir>/<name>` from the starter of the head kind: the model and eval files with a seeded generator per set and a rule baseline, `src/decode.ts`, `src/index.ts`, `src/weights.ts`, `AGENTS.md`, `SPEC.md`, a CI workflow, `package.json` with `gpu-engine`, `typescript` and `@types/node` as devDependencies and the `build` (`gpu-engine build`) and `typecheck` (`tsc -p .`) scripts. It writes no data and no data folder: the generators run on the first `loop`, which writes `data/train/`, `data/dev/` and `data/test/`. The first `loop` of a starter trains three seeds in a few seconds, beats the rule baseline on dev and leaves room to tune: the starter's `SPEC.md` names the layer its data needs.

It then prints the next steps: `cd` into the package, install gpu-engine, `npx gpu-engine doctor` and `npx gpu-engine loop --log "starter"`. Without gpu-engine installed anywhere, run it through npx; the whole quick start:

```sh
npx gpu-engine@latest new my-model --head tag
cd my-model
npm install
npx gpu-engine doctor
npx gpu-engine loop --log "starter"
npx gpu-engine promote
npm run build
```

| Flag     | Value                         | What it does                                       |
| -------- | ----------------------------- | -------------------------------------------------- |
| `--head` | `tag`, `pooled` or `retrieve` | Required. The head kind of the starter             |
| `--dir`  | a path                        | Where to create the package (default: working dir) |

The name must match `^[a-z][a-z0-9-]{0,63}$` (`NEW_NAME_INVALID`). It never overwrites: a target folder holding any file is `NEW_TARGET_EXISTS`.

## loop

```sh
gpu-engine loop [--log "<idea>"] [--status kept|dropped] [--regenerate train|dev|train,dev] [--dir <path>]
gpu-engine loop --fail [--set <name>] [--dir <path>]
gpu-engine loop --mark kept|dropped [--dir <path>]
```

One try: level 1 scan, data step, training, dev table with baselines and oracle, gate lines, candidate in `.gpu-engine/`, one row in `tries.jsonl`. Exit 1 when a check or a gate line fails. While it trains it prints one line per finished seed: `train: seed 2 done (2/3), best dev 0.917 at epoch 9, 420 steps, 3.1 s, stopped by epochs`.

| Flag           | Value                         | What it does                                                                                                          |
| -------------- | ----------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `--log`        | the idea, quoted              | What this try changes, written to the try's `idea`                                                                    |
| `--status`     | `kept` or `dropped`           | Marks this try before it runs; `--mark` records it after                                                              |
| `--regenerate` | `train`, `dev` or `train,dev` | Rewrite those generated files from their generators and drop their lock entries, then run the try; never the test set |
| `--fail`       |                               | Train nothing; list every dev example the candidate gets wrong                                                        |
| `--set`        | a dev set name                | With `--fail`, only that dev set                                                                                      |
| `--mark`       | `kept` or `dropped`           | Train nothing; record the decision on the last try, once                                                              |
| `--dir`        | a path                        | The model package folder                                                                                              |

`--set` needs `--fail`. `--fail` takes neither `--log`, `--status` nor `--regenerate`, since it appends no try. `--mark` takes no other flag but `--dir`.

## promote

```sh
gpu-engine promote [--dir <path>]
gpu-engine promote --verify [--dir <path>]
gpu-engine promote --seal [--key-out <path>] [--dir <path>]
gpu-engine promote --scan [--dir <path>]
```

`promote` alone needs a fresh candidate from `loop`, gates dev, the budgets and the data before it reads anything, then reads the test set once, scores and gates it, and on a pass writes the promoted model. `--verify` is the CI gate: it checks the committed promotion without reading test data. `--seal` turns on level 3: it encrypts the test set so only CI can read it. `--scan` checks the files the promote workflow commits for test inputs and repairs them; it exits 0 when they were clean and 3 after a repair, and the workflow commits only after one of those two.

| Flag        | Value  | What it does                                                                                           |
| ----------- | ------ | ------------------------------------------------------------------------------------------------------ |
| `--verify`  |        | Check the committed promotion without reading test data                                                |
| `--seal`    |        | Encrypt the test set and require CI and the key for every later `promote`                              |
| `--key-out` | a path | With `--seal`, where to write the key (default `~/.gpu-engine/keys/<name>.key`, outside the tree)      |
| `--scan`    |        | Scan the files the promote workflow commits for test inputs and repair them (needs the key at level 3) |
| `--dir`     | a path | The model package folder                                                                               |

`--verify` takes neither `--seal` nor `--key-out`, `--scan` takes none of `--verify`, `--seal` and `--key-out`, and `--key-out` needs `--seal`. `--seal` refuses while the eval file declares a test generator (`SEAL_GENERATOR_FOUND`).

At level 3, `promote` refuses outside CI (`PROMOTE_OUTSIDE_CI`) and without the key in `GPU_ENGINE_TEST_KEY` (`SEAL_KEY_MISSING`, `SEAL_KEY_INVALID`).

## parity

```sh
gpu-engine parity [--dir <path>]
```

Compares the promoted weights on the trainer's forward pass, the CPU runtime and WGSL, on every dev input and four edge inputs, and writes `parity.json`. Needs `report.json` and the `webgpu` package as a devDependency of the model package with a Vulkan driver (`PARITY_ADAPTER_MISSING`). Flags: `--dir`.

## inspect

```sh
gpu-engine inspect "<text>" [--dir <path>]
```

Tokens, feature rows, the weights file and the definition hash it carries, raw logits, head output, decoded result, backend and reason for one input, on the weights trained from the model file as it is now: the last candidate when it was, else the promoted weights. Every flag is off. Flags: `--dir`.

## doctor

```sh
gpu-engine doctor [--dir <path>]
```

Every check that needs no training and no test read, each finding with its code, why and fix. Exit 1 on any finding. Flags: `--dir`.

## build

`build` writes `dist/index.mjs` and `dist/index.d.mts` in full to temporary files beside their targets, then renames them into place, so a failed write (a full disk, or an existing target that is a directory or read-only) leaves the old pair and the rest of `dist/` as they were. A build stopped between the two renames leaves the new `dist/index.mjs` beside the old `dist/index.d.mts` until the next build. `build` preserves existing file permissions and writes through symbolic links, creating missing targets. Other hard links keep the old contents.

```sh
gpu-engine build [--dir <path>]
```

What the package ships, run by `npm run build`. For a `retrieve` head it first writes `src/table.ts` from the table the eval names (`table`), the one the harness evaluated. Then it bundles `src/index.ts`, the gpu-engine runtime (minified when gpu-engine was packed) and the weights into `dist/index.mjs`, one ES module that imports nothing and starts with a `/*! ... */` comment holding the MIT notices of the code it bundles, and writes `dist/index.d.mts`, the declarations of every export with every type they use, so an app with `strict` and `skipLibCheck: false` typechecks against the package alone. A `tag` or `pooled` package ships without the code that only a `retrieve` head runs, so `retrieve` weights loaded through it return `RUN_HEAD_MISSING`. It reads imports with a tokenizer, so comments, strings and templates that mention `import` are left alone. It drops each module's hashbang and `//# sourceMappingURL=` comments, but keeps the same text inside a string or a template. It prints each file with its bytes and Brotli bytes. Exit 1 with `BUILD_SOURCE_UNSUPPORTED` (a dynamic `import()`, a JSON import, a Node built-in, a cycle, an exported `let` or `var`, a top-level `await`, or declarations that would not typecheck), `BUILD_IMPORT_UNRESOLVED` (a missing file or package) or `BUILD_TYPES_FAILED` (no TypeScript, a type error, or an export it cannot declare), before anything in `dist/` is written. Flags: `--dir`.
