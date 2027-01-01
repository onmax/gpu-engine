# Harness

The harness takes a model from definition to release: data, training, the dev loop, the sealed test set, promotion, parity and ship checks. It runs in Node, from the `gpu-engine` CLI or the `gpu-engine/harness` entry. [SPEC.md](../SPEC.md) sections 6 to 8 and 10 are the normative text; [cli.md](./cli.md) lists every command and flag.

## The model package

`gpu-engine new <name> --head tag|pooled|retrieve` writes one. Every command runs in its folder (or `--dir`) and finds exactly one `*.model.ts` and one `*.eval.ts`.

```
<name>.model.ts     defineModel: input, net, head, quant, budgets
<name>.eval.ts      defineEval(model, ...): sets, data, train, decode, metric, baselines, gate, parity, ship
src/decode.ts       your decode step, shared by the eval and the shipped entry
src/index.ts        the shipped entry: load({ backend, gpu?, device? }), then run(text), inspect() and destroy()
src/weights.ts      the promoted weights as lowercase hex, written by promote
src/table.ts        retrieve only: the eval's table as a module, written by gpu-engine build
dist/               not committed: index.mjs and index.d.mts, written by gpu-engine build
data/train/*.jsonl  data/dev/*.jsonl  data/test/*.jsonl    one file is one named set
data.lock.json      file hashes, row counts and test fingerprints
tries.jsonl         one row per loop try, dev scores only
reads.jsonl         every touch of the test set
gate.json           level and the promoted scores
report.json         what the last promotion measured
MODEL_CARD.md  RESULTS.md     generated from report.json
parity.json         the last parity run
weights/<name>.bin  the promoted weights file
.gpu-engine/        not committed: the candidate and checkpoints from the last loop
```

The CLI loads the two files with Node's own type stripping, so they use erasable TypeScript only and `.ts` extensions in relative imports. Their `import ... from 'gpu-engine'` resolves to the built package.

## The eval file

Nothing in `defineEval` has a default: the data, the training run, the gate and parity are always written out.

```ts
import model from './my-model.model.ts'

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Result>({
    seed: 1,
    minSize: { train: 600, dev: 120, test: 120 },
    generate: { train, dev, test },
  }),
  train: { seeds: [1, 2], epochs: 12, batch: 16, learningRate: 0.02, warmup: 0.1, budgetSeconds: 30 },
  decode,
  metric: (pred, gold) => (pred.count === gold.count && pred.item === gold.item ? 1 : 0),
  baselines: { rules },
  gate: { floors: 'promoted', noise: 0.03 },
  parity: { tolerance: 1e-3 },
  ship: { brotliBytes: 40_000, files: ['dist/index.mjs', 'dist/index.d.mts'] },
})
```

- The model comes first, so the eval needs no type arguments: `decode` gets the head output the model's head gives (`ModelOutput<typeof model>`) and the input (`EvalInput<typeof model>`, the text for a model without flag rows), and what it returns types `metric` and the baselines. Without `decode` the result is the head output. Write `decode` before `metric`: TypeScript infers the result from the first of them it reads. `defineEval({ ... })` without the model is `DEFINE_EVAL_MODEL`.
- `defineEval` checks every option when the file loads and throws a `DEFINE_*` code naming the first bad one: `DEFINE_DATA_INVALID` (`seed`, `minSize`, `generate`), `DEFINE_TRAIN_INVALID` (`seeds` non-empty and distinct integers, positive integer `epochs` and `batch`, finite `learningRate` and `budgetSeconds` above 0, `warmup` from 0 up to 1, positive integer `negatives`), `DEFINE_GATE_INVALID` (finite `noise` of at least 0), `DEFINE_PARITY_INVALID` (finite `tolerance` of at least 0), `DEFINE_SHIP_INVALID` and `DEFINE_EVAL_INVALID` (`metric`, `decode`, `baselines`). The model's `name` must be lowercase letters, digits and `-`, starting with a letter (`DEFINE_NAME_INVALID`), since it names `weights/<name>.bin`.
- `sets` must point inside `data/train/`, `data/dev/` and `data/test/` (`DEFINE_SET_FOLDER`). The test set is wrapped in `sealed(...)`, the only place code may name its folder.
- `train.seeds` run one after another; the budget `budgetSeconds` is split across them. A `retrieve` head also needs `train.negatives`.
- `baselines` are plain functions from input to result, scored beside the model. Write at least one rule baseline: a model that does not beat it is not worth its bytes.
- `table` (retrieve heads only) is a JSONL file of `{ "id", "text" }` rows outside the set folders.

## Data

A row is one JSON object per line:

```json
{ "input": "Ana bought 3 pens", "gold": ["other", "other", "count", "item"], "group": "train-bought", "vocab": ["Ana"] }
```

`input` is text or `{ text, flags }`. `gold` is one label per token for a `tag` head, one label for a `pooled` class head, an array of numbers for a values head, an array of table ids for a `retrieve` head. `expect` (optional) is the decoded result to score against, when it is not `decode(gold)`. `group` names where the row came from, such as a sentence frame or a domain; `vocab` lists words no two sets may share.

Every command that trains runs the data step first:

1. Generate. Each `generate.<set>` is `(random) => rows`, seeded from `data.seed`. It runs only when the set's folder holds no file, and never rewrites a file, so an existing test set is never touched. Each generator is optional. Before `promote --seal`, remove `generate.test` (`SEAL_GENERATOR_FOUND`): with it and the seed, anyone could rebuild the sealed rows.
2. Compare. The train and dev generators run again in memory, and a generated file that is not what its generator writes now is `DATA_GENERATOR_CHANGED`, so an edited generator is never silently ignored. Accept the edit with `loop --regenerate train`, `dev` or `train,dev`: it rewrites those files and drops their lock entries, which the data step records again. The test generator is never run again. `doctor` runs no generator and skips this check.
3. Check. The section 7 checks: every set exists and meets `minSize`, rows fit the head, no example is in two sets after normalising case and whitespace, no `group` or `vocab` word is shared by sets, and every file matches its hash in `data.lock.json`. Each failure names files and counts, never examples.
4. Record. A set without an entry in `data.lock.json` gets one once every check passes.

The lock is never rewritten, except that `loop --regenerate` drops the entries of the sets it rewrites. To accept a changed file you wrote by hand, delete that set's entry by hand and rerun `loop`; the change then shows in the diff.

Split by group, not by row: if dev and test hold sentences from the frames train learned, a model that memorised the frames scores well and generalises to nothing. Give each set its own groups, and its own `vocab` when the model must handle words it never saw.

## Scores

Every score table has one column per set and one row per method:

| Row           | Score of each example                      |
| ------------- | ------------------------------------------ |
| model         | `metric(decode(output, input), reference)` |
| each baseline | `metric(baseline(input), reference)`       |
| oracle        | `metric(decode(gold, input), reference)`   |

The reference is `expect` when the row has one, else `decode(gold, input)`. The oracle is the ceiling the decode step allows: when it is below 1, the decode loses information and no model can fix that. The model is always scored on its quantized weights; a float score is never reported.

## Loop

`gpu-engine loop --log "<idea>"` runs one try: the level 1 scan, the data step, training on train with dev as the scorer, then the dev table and the gate. It writes the candidate to `.gpu-engine/` and appends one row to `tries.jsonl`. It exits 0 when every gate line passes, 1 otherwise; the candidate and the try are written either way. `train.budgetSeconds` caps the training time; keep a try under a minute so you can run many.

`gpu-engine loop --fail [--set <name>]` trains nothing. It scores the candidate on dev and prints every dev example where the model scores below the oracle, with its input, reference and result. It never touches the test set.

`gpu-engine loop --mark kept|dropped` trains nothing either. Once you have read a try's dev score and kept or reverted the change, it records that decision as the `status` of the last row of `tries.jsonl`. It refuses (`CLI_FLAG_INVALID`) when there is no try or the last try already has a status.

### Tries log

`tries.jsonl` is append-only, one JSON row per line and one row per try (shown across lines here):

```json
{
  "at": "2026-11-21T17:52:30.334Z",
  "commit": "none",
  "dirty": false,
  "idea": "starter",
  "status": null,
  "definition": "877fc88ef32374fd",
  "seeds": [1, 2],
  "dev": { "main": 1 },
  "devScore": 1,
  "devSpread": 0.008,
  "brotliBytes": 3409,
  "macsPerToken": 944,
  "trainSeconds": 1.26,
  "gate": "pass"
}
```

`idea` is `--log`, `status` is `kept` or `dropped` from `--status` or a later `loop --mark` (null until then), `definition` the model's hash, `devScore` the mean over dev sets, `devSpread` the best minus the worst seed's dev score, `dirty` whether the git working tree had uncommitted changes (the harness's own `tries.jsonl` and `reads.jsonl` do not count). A line that is not a tries row, such as half a line a killed `loop` left, stops `loop` and `loop --mark` with `PROJECT_STATE_INVALID`; so does a `.gpu-engine/candidate.json` that does not parse or records other weights than `candidate.bin`, which the next `loop` replaces. A `loop` that stops while it writes the candidate leaves none, so `loop --fail` and `promote` say `PROMOTE_CANDIDATE_MISSING` rather than read the last candidate's metadata beside new weights. A try where a seed's loss stopped being finite adds `diverged`, the seed to the step, such as `{ "2": 14 }`, and `loop` prints one `note: training diverged ...` line; when no checkpoint of a seed stayed finite, `loop` exits 1 with `TRAIN_DIVERGED`. The key list is closed and any key matching `/test/i` is refused, so a try never carries a test score.

## Gate

`gate.json` is `{ level, promoted }`; `promoted` stays null until the first promotion. Each gate line passes or fails with a code:

| Line   | Passes when                                                      | Code                     |
| ------ | ---------------------------------------------------------------- | ------------------------ |
| Floor  | Each set scores at least the promoted score minus `gate.noise`   | `GATE_FLOOR_FAILED`      |
| Budget | The weights file's Brotli bytes are within `budgets.brotliBytes` | `BUDGET_BYTES_EXCEEDED`  |
| Budget | `macsPerToken` is within `budgets.macsPerToken`                  | `DEFINE_BUDGET_EXCEEDED` |
| Data   | Every data file matches `data.lock.json`                         | `DATA_HASH_CHANGED`      |

`loop` gates dev; `promote` gates dev and test. On the first promotion every floor passes. A set that was promoted and has no score now fails, so removing a set cannot skip its floor. The floor line prints the seed spread next to `noise`: a spread wider than `noise` means the floor sits inside seed-to-seed variation, so add seeds or raise `noise` with that number as the reason.

## Promote

`gpu-engine promote` turns the candidate into the promoted model, without training. It refuses a missing or stale candidate (`PROMOTE_CANDIDATE_MISSING`, `PROMOTE_CANDIDATE_STALE`: run `loop`), then reads the test set once, counted in `reads.jsonl`, scores dev and test, and runs the gate. On a pass it writes `weights/<name>.bin`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md` and `RESULTS.md`. On a failure it prints the tables and the gate and writes nothing.

The test set leaves `promote` as per-set aggregates only. Every string it prints or writes is first scanned for test inputs (`DATA_TEST_PRINTED`), and the package's own output is muted from the read on: `console` and `process.stdout` and `process.stderr`, references saved when the package loaded and output deferred to a microtask, `process.nextTick` or a zero-delay timer included. Any attempt is `DATA_TEST_PRINTED`, and the `gpu-engine` process stays muted until it exits. [sealed-test-set.md](./sealed-test-set.md) explains the levels and `promote --seal`.

`report.json` holds the date, commit, definition hash, the weights' SHA-256, bytes and Brotli bytes, parameters, multiply-adds, the training run (seeds, chosen seed, steps, seconds, dev score per seed), the data hashes (a retrieve head's table included), the dev and test tables, the gate lines, `testReads` and the level. `MODEL_CARD.md` and `RESULTS.md` are rendered from it by pure functions and must not be edited by hand.

## Verify

`gpu-engine promote --verify` is the CI gate. It reads no test data. It checks the level 1 scan, the data checks and hashes against the report, the model file's hash, the weights file, a fresh dev score against the report's dev table, `gate.json`, the budgets and dev floors, the read count in `reads.jsonl`, and that `MODEL_CARD.md`, `RESULTS.md` and `src/weights.ts` regenerate byte-identical. Any difference exits 1 with its code (`VERIFY_*`, `DATA_HASH_CHANGED`, `WEIGHTS_DEFINITION_MISMATCH`, `GATE_FLOOR_FAILED`, the budget codes).

After a promotion, a changed model file fails verify with `WEIGHTS_DEFINITION_MISMATCH` until the tuned model is promoted. That is expected while tuning: promote once when the tuning is done.

Verify cannot re-measure test scores without a read, so it checks that the report, `gate.json` and the generated files agree on them. An edit to all of them together shows only in the repository history.

## Doctor

`gpu-engine doctor` runs every check that needs no training and no test read: the model and eval files load with their definition checks, the level 1 scan, the data checks with a digest of the test set, `gate.json`, the promoted weights against the byte budget, the report against the package, the ship checks when `dist/` exists, and the level 3 checks when sealed. It prints each finding with its code, why and fix, a `pass` or `note` line for every clean check, and exits 1 on any finding. It writes no data and runs no function the package supplies. A fresh package from `new` passes. A model file changed after the promotion is a note, not a finding: it is the normal state while tuning, and the note says that `promote --verify` fails until you promote once.

## Inspect

`gpu-engine inspect "<text>"` shows what the model does with one input: the tokens with offsets, the feature rows of each token, the weights file it runs and the definition hash that file carries, the raw logits, the head output and the decoded result, the backend and the reason it was chosen. It runs the weights trained from the model file as it is now: the last candidate when it was, else the promoted weights, with a note saying which and why. When neither was, it exits 1 with `WEIGHTS_DEFINITION_MISMATCH`. A `retrieve` table is checked by the data step's rules (`DATA_SET_MISSING`, `DATA_ROW_INVALID`). It never touches the test set.

## Parity

`gpu-engine parity` compares the promoted weights on three paths: the trainer's forward pass, the CPU runtime and the WGSL runtime. The fixtures are every dev input plus four edge inputs: empty text, one token, exactly `input.max` tokens and `input.max + 3` tokens. Never the test set.

1. Trainer and CPU must be bitwise identical.
2. CPU and WGSL must decode to the same result on every fixture (`PARITY_DECODE_DIFFERS`) and stay within `eval.parity.tolerance` on every logit (`PARITY_TOLERANCE_EXCEEDED`).

WGSL needs the `webgpu` package as a devDependency of the model package and a Vulkan driver (`PARITY_ADAPTER_MISSING` names the install). On a pass it writes `parity.json` with the adapter name, the tolerance, the fixture count and the largest difference, and regenerates `MODEL_CARD.md`. Parity in this repository's CI runs on a software adapter (llvmpipe), so `parity.json` records `realGpu: "not run"`. Parity runs in Node, so the model card says `Real browser: not run`; an older `parity.json` with a `realBrowser` field still reads. Parity destroys the models it loads, so no GPU device outlives the command. On an adapter whose name is not a software rasterizer's, parity records its CPU and WGSL result as `realGpu` and prints it as the real GPU line.

## Ship

`npm run build` runs `gpu-engine build` ([cli.md](./cli.md#build)): it bundles `src/index.ts` with the gpu-engine runtime and the hex weights into `dist/index.mjs`, one ES module that imports nothing with the MIT notices in its first comment, and declares its exports in `dist/index.d.mts`. A `retrieve` head's `src/table.ts` is rewritten first from the table the eval names, so the package ships the table the harness evaluated. A `tag` or `pooled` package ships without the code that only a `retrieve` head runs. `npm run typecheck` runs `tsc -p .` on the package. When `dist/` exists, `doctor` also runs the ship checks. They look at the package the way npm would publish it (`npm pack --dry-run`) and write nothing:

| Check                                                                                                                       | Code                    |
| --------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `package.json` parses and `npm pack --dry-run --json` lists the packed files                                                | `SHIP_PACKAGE_INVALID`  |
| No `dependencies` (or peer, optional, bundled) field, and no packed script imports anything                                 | `SHIP_DEPENDENCY_FOUND` |
| Once `weights/<name>.bin` exists, a packed file holds it as lowercase hex, so the build has the promoted model              | `SHIP_BUILD_STALE`      |
| A `retrieve` head's packed files hold every row of the eval's table, and the table still has the hash `report.json` records | `SHIP_BUILD_STALE`      |
| Every packed file is `package.json` or a path in `eval.ship.files`                                                          | `SHIP_FILE_NOT_ALLOWED` |
| The packed files' Brotli bytes, summed, are within `eval.ship.brotliBytes`                                                  | `SHIP_SIZE_EXCEEDED`    |

Without `ship` in the eval file the last two checks do not run, and doctor says so. The scaffolded `.github/workflows/ci.yml` builds, runs `doctor`, then `promote --verify` once `report.json` exists, every step under `set -euo pipefail`. After a `promote` or a table change, run `npm run build` again: until then the build holds the old weights or table (`SHIP_BUILD_STALE`).

## Diagnostics

Every code, its why and its fix: [diagnostics.md](./diagnostics.md). Messages name files and counts, never examples.
