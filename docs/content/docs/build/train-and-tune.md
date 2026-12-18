---
title: Train and tune
description: Set explicit TrainOptions, run the TypeScript trainer with int6 QAT, and tune on dev with gpu-engine loop.
navigation.order: 3
icon: i-lucide-sliders-horizontal
---

> [!NOTE]
> Warm start, distillation and budget-bounded sweeps are planned for a later version (SPEC section 6, no milestone assigned). Everything else on this page works today. See [Status](/docs/start/status).

## Explicit training options

`defineEval` has no training defaults. Set all six `TrainOptions` fields, plus `negatives` for `retrieve` heads:

```ts
import type { TrainOptions } from 'gpu-engine'

const train: TrainOptions = {
  seeds: [1, 2, 3],
  epochs: 20,
  batch: 32,
  learningRate: 0.01,
  warmup: 0.1,
  budgetSeconds: 40,
}
```

| Field           | Rule                                                                             |
| --------------- | -------------------------------------------------------------------------------- |
| `seeds`         | Non-empty list of distinct safe integers, run one by one                         |
| `epochs`        | Positive integer passes over train                                               |
| `batch`         | Positive integer examples per step                                               |
| `learningRate`  | Peak rate (`> 0`)                                                                |
| `warmup`        | Share of steps spent on linear warm-up (`0 <= warmup < 1`)                       |
| `budgetSeconds` | Wall-clock seconds shared across all seeds (`> 0`)                               |
| `negatives`     | `retrieve` only: positive integer count of other table rows per example per step |

`defineEval` and `train` throw `DEFINE_TRAIN_INVALID` if any field breaks these rules.

## The TypeScript trainer

`train(definition, { train, dev, table? }, options, score?)` in `gpu-engine/harness` runs in memory using hand-written backward passes. It does no file I/O and returns `Float32Array` weights.

```ts
import { readFile } from 'node:fs/promises'
import type { Example } from 'gpu-engine'
import { encode, toWeightsFile, train } from 'gpu-engine/harness'
import model from './my-model.model.ts'

const read = async (path: string): Promise<Example[]> =>
  (await readFile(path, 'utf8'))
    .split('\n')
    .filter((line) => line.trim() !== '')
    .map((line) => JSON.parse(line) as Example)

const result = await train(
  model,
  { train: await read('data/train/main.jsonl'), dev: await read('data/dev/main.jsonl') },
  { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
)
console.log(result.seed, result.checkpoint, result.devBySeed, result.stoppedBy)
const bytes = encode(toWeightsFile(result.plan, result.weights))
```

- **Forward and backward.** Each example featurizes once. Every step calls the CPU runtime's `forward` with caches, computes head loss, walks `backward` back to `embed`, and averages batch gradients.
- **Retrieve heads.** Pass `data.table` (`RUN_TABLE_MISSING` without) and `options.negatives`. Table rows featurize once. Each example scores its gold rows plus `options.negatives` random other rows (without replacement, or all remaining rows) with dot products and softmax cross-entropy, updating both sides of the shared tower. The default dev score is minus mean loss over the whole table.
- **Adam and schedule.** Bias-corrected Adam (`beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-8`) runs `total = epochs * ceil(train.length / batch)` steps. The learning rate ramps linearly for `W = round(warmup * total)` steps, then decays with a cosine curve to 0.
- **Seeds and budget.** Each seed starts ops in plan order from mulberry32 (`createRandom(seed)`), using that stream for epoch shuffles and `retrieve` negatives. One seed produces bit-identical weights unless time runs out. Remaining `budgetSeconds` splits evenly across remaining seeds, stopping after the current step with `stoppedBy: 'budget'`.
- **Checkpoints and divergence.** After each epoch and on a budget stop, weights are quantized (when `quant` is set) and passed to `score` (higher is better; defaults to minus mean dev loss). Each seed keeps `best` (earliest on a tie) and `last`. `train` returns the best seed's `best` (first on a tie), `devBySeed` and `runs`. Non-finite loss or weights stop that seed at `divergedAt`; no finite checkpoint throws `TRAIN_DIVERGED`.
- **Data errors.** Bad gold throws `DATA_ROW_INVALID`, unknown labels or table ids throw `DATA_LABEL_UNKNOWN`, and empty train or dev sets throw `DATA_SET_TOO_SMALL`.

Initial weights are listed in [Layer catalog](/docs/reference/layers).

### Trainer scaling limit

Proven up to about 130,000 parameters, mostly embedding rows (examples train 3,519 to 131,888 parameters in 2 to 49 seconds across all seeds). Larger models were not tried. Train them outside gpu-engine, such as in PyTorch, and export to [the weights file](/docs/build/run-a-model#the-weights-file).

## Quantization-aware training

Add `quant: int6({ qatFrom })` for symmetric per-tensor int6 QAT starting at step `round(qatFrom * total)` (0-indexed). Each tensor uses `scale = float32(max |w| / 31)`, `level = clamp(Math.round(w / scale), -31, 31)` and `float32(level * scale)` (0 for all-zero tensors). Forward and backward run on quantized weights while Adam updates float32 master weights. QAT and the encoder share `quantizeInto`, so training matches `loadModel` bit for bit, and `dequantize(file, plan)` in `gpu-engine/harness` recovers those float32 values. With `quant`, `score` and `result.weights` never use float weights.

## The dev tune loop

```sh
gpu-engine loop --log "hidden 12"
```

Run one dev try with `--log`, `--status kept|dropped`, or `--regenerate train|dev|train,dev` (see [CLI](/docs/reference/cli)):

1. Runs the level 1 `data/test` scan and [data step](/docs/build/data-and-splits) after `--regenerate`. Any error, including `DATA_GENERATOR_CHANGED`, exits 1 before training.
2. Trains on all train sets combined, scoring dev epochs by mean `metric` across dev sets.
3. Writes `.gpu-engine/candidate.bin`, `.gpu-engine/candidate.json` and per-seed checkpoints (`seed-<seed>-best.bin`, `seed-<seed>-last.bin`).
4. Prints per-seed dev scores, any divergence note (lower `learningRate` or raise `warmup`), the dev table (model, baselines, oracle) and gate lines, appends to `tries.jsonl`, and exits 0 if every gate passes or 1 otherwise. Both files are written either way.

`candidate.json` saves the definition hash, locked data hashes (including `table` for `retrieve`), seeds, scores, `brotliBytes` and `macsPerToken`. Editing the model, data or table makes `promote` fail with `PROMOTE_CANDIDATE_STALE`. A corrupt file throws `PROJECT_STATE_INVALID` until the next `loop`.

```sh
gpu-engine loop --fail --set main   # dev misses below oracle; never trains or reads data/test/
gpu-engine loop --mark kept         # set status on the last tries.jsonl row once (kept|dropped)
```

`loop --fail` checks candidate freshness (`PROMOTE_CANDIDATE_MISSING`, `PROMOTE_CANDIDATE_STALE`) and prints dev misses. `loop --mark` sets a `null` status once and throws `CLI_FLAG_INVALID` if empty, already set, or paired with flags besides `--dir`.

## The tries log

`tries.jsonl` is append-only with 14 required keys plus optional `diverged`. Only `loop --mark` edits it:

```json
{
  "at": "2026-11-21T12:00:00.000Z",
  "commit": "<git HEAD, or none>",
  "dirty": false,
  "idea": "<--log, or an empty string>",
  "status": "kept | dropped | null",
  "definition": "<definition hash>",
  "seeds": [1, 2, 3],
  "dev": { "<dev set>": 0.94 },
  "devScore": 0.94,
  "devSpread": 0.01,
  "brotliBytes": 1234,
  "macsPerToken": 900,
  "trainSeconds": 4.2,
  "gate": "pass | fail"
}
```

`diverged` maps diverged seeds to their step (such as `{ "2": 14 }`). `dirty` is `true` for uncommitted changes after the data step, ignoring `tries.jsonl` and `reads.jsonl`. `devSpread` is highest minus lowest seed dev score (`0` for one seed), and `brotliBytes` uses Brotli quality 11. Unknown keys throw `TypeError`, `/test/i` keys fail with `DATA_TEST_PRINTED`, and broken lines fail with `PROJECT_STATE_INVALID`.

Change one thing per try, log it with `--log`, mark it with `--mark`, and stay on dev until ready to promote ([Rules for agents](/docs/start/agents)).
