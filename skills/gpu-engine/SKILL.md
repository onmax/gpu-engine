---
name: gpu-engine
description: Build, tune, evaluate and ship a tiny gpu-engine model package. Use when working in a package made by `gpu-engine new`, when choosing its layers, reading `tries.jsonl` or `report.json`, or fixing a gpu-engine diagnostic code.
---

# gpu-engine

A model package holds one tiny model: `<name>.model.ts` (input, `net`, head, budgets), `<name>.eval.ts` (`defineEval(model, { ... })`: data, training, decode, metric, baselines, gate), `src/decode.ts` (your decode step) and three data sets. The eval takes the model first and infers every type from it and from `decode`, so it needs no type arguments; keep `decode` before `metric`. You find the layout by trying: change one thing, run `loop`, read the dev score, keep or revert. `promote` measures the result once on the sealed test set.

The package's `SPEC.md` says what this model is for; read it first. The library's docs are in `node_modules/gpu-engine/`: `docs/layers.md` (what each layer costs and when it helps), `docs/data.md` (bringing your own rows, splitting, the lock), `docs/harness.md`, `docs/cli.md`, `docs/runtime.md`, `docs/apps.md` (using the built package in an app), `docs/sealed-test-set.md`, `docs/weights-format.md` and `docs/diagnostics.md` (every code with its fix).

## Start

```sh
npx gpu-engine@latest new my-model --head tag   # or pooled, or retrieve
cd my-model
npm install
npx gpu-engine doctor
npx gpu-engine loop --log "starter"
```

Until gpu-engine's first release it is not on npm: run `pnpm pack` in a gpu-engine checkout, then `npx --package "$PWD/gpu-engine-0.0.0.tgz" gpu-engine new my-model --head tag` and, in the package, `npm install --save-dev <path>/gpu-engine-0.0.0.tgz` instead of `npm install`. `new` prints the steps that apply.

## Rules

- Tune on dev.
- Read scores from the promoted report, never from memory.
- Make one change per try.
- Log every try, kept or dropped.
- Never open the test set.

What they mean in practice:

- Every decision comes from the dev table `loop` prints. Test scores exist only in `report.json`, `MODEL_CARD.md` and `RESULTS.md`; quote them from there, with the file name.
- One change per try: one layer added or removed, one size, one training number. Two changes in one try cannot tell you which one helped.
- Run every try through `npx gpu-engine loop --log "<the change>"`, which appends it to `tries.jsonl`. Then keep the change or revert it, and record which with `npx gpu-engine loop --mark kept` or `--mark dropped`. Never edit or delete rows of `tries.jsonl`, `reads.jsonl` or `data.lock.json`, and never edit `report.json`, `gate.json`, `MODEL_CARD.md` or `RESULTS.md`.
- Commit before a try when you can: the row records the commit and `dirty`, so the try can be traced to its code.

## The loop

```sh
npx gpu-engine doctor                        # static checks; fix every finding first
npx gpu-engine loop --log "starter"          # train, dev table, gate, one row in tries.jsonl
npx gpu-engine loop --fail                   # the dev examples the candidate gets wrong
npx gpu-engine inspect "some input"          # tokens, features, logits, decoded result for one input
npx gpu-engine loop --mark kept             # after reading the score: record kept or dropped on that try
npx gpu-engine promote                       # once, when dev says the model is done
npx gpu-engine parity                        # trainer = CPU = WGSL; needs the webgpu devDependency
npm run build                                # gpu-engine build: dist/index.mjs (no imports) and dist/index.d.mts
```

`loop` exits 1 when a gate line fails: a dev score below the promoted floor, a budget, or a changed data file. The candidate and the try are written either way.

After a promotion, keep tuning the same way. Once the model file changes, `inspect` runs the candidate trained from it, `doctor` prints a note, and `promote --verify` (so CI) fails with `WEIGHTS_DEFINITION_MISMATCH`. That is expected while tuning: promote once when dev says the new model is done, never just to clear the message.

## Changing the data

Generators write a set only into an empty folder, so `loop` checks that the train and dev files are still what their generators write. After you edit a generator, `loop` stops with `DATA_GENERATOR_CHANGED`. Accept the change with:

```sh
npx gpu-engine loop --regenerate train --log "<the data change>"   # or dev, or train,dev
```

It rewrites the named files from their generators, drops their entries from `data.lock.json`, records the new hashes and trains. Commit the new files and lock with the change. A changed dev set moves every dev score, so compare tries only within one dev set, and a promoted floor measured on the old dev set may fail. The test set is never regenerated: to change it, write new rows by hand in new groups, delete its lock entry, and say so in `SPEC.md`. Rows you write by hand go in another file of the set, never in the generated one.

## Starting layouts

Every `net` is an explicit list; there are no presets. Start from the row that matches the task, run `loop`, then tune. All rows use `rows: [f.shape(), f.hash({ buckets: 256, k: 2 })]` and `quant: int6({ qatFrom: 0.7 })`, with `f`, `l`, `h` and `int6` from `gpu-engine` (`features`, `layers`, `heads`). Costs are from `plan()`: multiply-adds per token, and int6 bytes before Brotli (the trained file is smaller, since unused hash rows stay zero).

| Task                                               | `max` | `net`                                                                                                            | `head`                           | Multiply-adds | Bytes |
| -------------------------------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------- | ------------- | ----- |
| Tag tokens, label set by the next or previous word | 16    | `[l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })]`                        | `h.tag({ labels })`, 3 labels    | 416           | 3531  |
| Tag tokens, label set by words farther away        | 16    | `[l.embed({ size: 16 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'relu' })]` | `h.tag({ labels })`, 3 labels    | 944           | 3939  |
| One class per input, marker words decide           | 12    | `[l.embed({ size: 12 }), l.conv({ taps: 3 }), l.dense({ size: 12, activation: 'relu' })]`                        | `h.pooled({ labels })`, 3 labels | 324           | 2640  |
| One class per input, word order decides            | 12    | `[l.embed({ size: 12 }), l.conv({ taps: 3 }), l.biScan({ size: 8 }), l.dense({ size: 12, activation: 'relu' })]` | `h.pooled({ labels })`, 3 labels | 772           | 2988  |
| A few numbers per input                            | 16    | `[l.embed({ size: 16 }), l.biScan({ size: 8 }), l.dense({ size: 16, activation: 'tanh' })]`                      | `h.pooled({ outputs: 2 })`       | 944           | 3902  |
| Rank the rows of a table                           | 12    | `[l.embed({ size: 16 }), l.dense({ size: 16, activation: 'tanh' })]`                                             | `h.retrieve({ size: 16 })`       | 864           | 3840  |

The `gpu-engine new` starters use the first (tag), third (pooled, 2 labels, `max` 16) and last (retrieve) rows. On their generated data each first `loop` trains three seeds in under five seconds and beats its rule baseline with room left: part of each starter's data needs the layer its row leaves out (`biScan` for tag and pooled, `conv` for retrieve), as its `SPEC.md` says. Set `max` above the longest input you expect: tokens past it get no output.

## Tuning

Read the dev table first. It has three rows: the model, each baseline, and the oracle (the gold run through your decode step).

| What you see                               | What to try                                                                                                                                                             |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The oracle is below 1                      | The decode or the gold loses information. Fix `src/decode.ts` or the data; no layer can beat the oracle                                                                 |
| The model is at or below the rule baseline | Run `loop --fail` and read the misses. If they need context, add `conv({ taps: 3 })`; if they need words farther away, add `biScan`                                     |
| Misses on words dev has and train does not | Unseen words land on hash rows that stayed zero, so only `shape` and the neighbours carry them. Add context layers or vary the training words; more buckets do not help |
| Seed spread above `gate.noise`             | The score is inside seed noise. Add a seed, lower `learningRate`, or add epochs                                                                                         |
| `stopped by budget` in the train line      | The run did not finish its epochs. Raise `budgetSeconds` or shrink the model                                                                                            |
| Brotli bytes over budget                   | Lower `buckets` or `embed` size first: the `embed` table is most of the bytes                                                                                           |
| Multiply-adds over budget                  | Shrink `biScan` or `dense` sizes: they grow with `size * in`                                                                                                            |
| A `relu` model stalls                      | Try `tanh` on that `dense`, or a lower `learningRate`                                                                                                                   |

Prefer the smallest model that holds the dev score: a try that keeps the score with fewer bytes or multiply-adds is a kept try. `docs/layers.md` gives each layer's cost formula and when it does not help.

## Reading tries.jsonl

One JSON row per try. Compare `devScore` (the mean over dev sets) with the best kept try, and read `devSpread` (best minus worst seed) against `gate.noise`: a gain smaller than the spread is noise. `definition` changes whenever the model file changes, so rows with the same hash are the same layout. `brotliBytes`, `macsPerToken` and `trainSeconds` are the cost. `gate` is `pass` or `fail`. `diverged`, present only when a seed's loss stopped being finite, maps the seed to the step: lower `learningRate` or raise `warmup` before reading that try's score. There is never a test score in it.

## Reading the promoted report

`report.json` (and `RESULTS.md`, rendered from it): `test.<set>` holds `model`, `baselines` and `oracle` for each test set, `dev.<set>` the same for dev; `testReads` counts every read of the test set; `level` is 2 (counted reads) or 3 (sealed); `gate` lists the lines the promotion passed. `MODEL_CARD.md` adds the parity result and the adapter it ran on. When parity ran on a software adapter (llvmpipe), say so; real GPU and real browser results are `not run` until someone runs them.

Report a model's quality as the test row of the last promotion, next to its baseline and oracle, and the read count.

## The test set

- Never open, print, list, copy or grep any file under the test folder, and never write code that names it. The only allowed mention is the `sealed(...)` call in the eval file; `doctor` and `loop` fail on any other (`DATA_TEST_READ`).
- Never promote to see how a change does. Each `promote` is a counted test read; promote once, when dev says the model is done.
- Never move rows between sets, edit a set to change its score, or delete a lock entry to hide a changed file.
- Never add a key with `test` in its name to a try or a log.
- If the test set was seen, say so plainly and replace it with new groups before the next promotion.
- For a guarantee instead of a rule, seal it: remove the test generator from the eval file, then `npx gpu-engine promote --seal` (`docs/sealed-test-set.md`).

## Diagnostics

Every failure prints `CODE: message`, then `why:` and `fix:`. Do what the fix says; `docs/diagnostics.md` lists all codes. Never weaken a check, raise `gate.noise` or `parity.tolerance`, or raise a budget without a measured reason written in the package's `SPEC.md`.
