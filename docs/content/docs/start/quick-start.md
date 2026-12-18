---
title: Quick start
description: Scaffold a model package, tune on dev, promote once on a sealed test set, check parity, and ship one zero-dependency module.
navigation.order: 2
layout: tutorial
tutorial: quickstart
icon: i-lucide-play
---

```sh
npx gpu-engine@latest new my-model --head tag
cd my-model
npm install
npx gpu-engine doctor
npx gpu-engine loop --log "starter"
npx gpu-engine promote
npm run build
```

Requires Node 24 or later. Pass `--head tag`, `pooled` or `retrieve`.

::tutorial-step{title="Scaffold a model package"}

## Scaffold a model package

```sh
npx gpu-engine@latest new my-model --head tag
cd my-model
npm install
npx gpu-engine doctor
```

`new` writes the model and eval files, `src/decode.ts`, `src/index.ts`, `src/weights.ts`, `AGENTS.md`, `SPEC.md` and config files, plus `data/table.jsonl` and `src/table.ts` for `retrieve`, with no data files yet. Names must match `^[a-z][a-z0-9-]{0,63}$` (`NEW_NAME_INVALID`, `DEFINE_NAME_INVALID`).

Starters generate data on the first `loop` and pass `doctor`. See [CLI](/docs/reference/cli) for all files and scripts.
::

::tutorial-step{title="Define the model"}

## Define the model

```ts [my-model.model.ts]
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'my-model',
  input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed({ size: 20 }), l.conv({ taps: 3 }), l.biScan({ size: 20 }), l.dense({ size: 20, activation: 'relu' })],
  head: h.tag({ labels: ['start', 'inside', 'none'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
})
```

Default-export `defineModel(...)` from one `*.model.ts` file, listing every layer in `net` with no presets. Bad layer order, shapes, labels or budgets throw `GpuEngineError` with a fix.

Keep the starter files to run steps 4 to 7, or update `src/decode.ts`, add data and keep `ship`. See [Define a model](/docs/build/define-a-model).
::

::tutorial-step{title="Define evaluation and data splits"}

## Define evaluation and data splits

```ts [my-model.eval.ts]
import { defineDataset, defineEval, sealed, tokenize } from 'gpu-engine'
import type { ModelOutput } from 'gpu-engine'
import model from './my-model.model.ts'

type Tags = ModelOutput<typeof model>

export default defineEval(model, {
  sets: { train: 'data/train/*.jsonl', dev: 'data/dev/*.jsonl', test: sealed('data/test/*.jsonl') },
  data: defineDataset<Tags>({ seed: 1, minSize: { train: 2_000, dev: 300, test: 300 } }),
  train: { seeds: [1, 2, 3], epochs: 20, batch: 32, learningRate: 0.01, warmup: 0.1, budgetSeconds: 40 },
  metric: (pred, gold) => (pred.length === gold.length && pred.every((tag, i) => tag === gold[i]) ? 1 : 0),
  baselines: { rules: (input) => tokenize(input).map((): Tags[number] => 'none') },
  gate: { floors: 'promoted', noise: 0.05 },
  parity: { tolerance: 1e-3 },
})
```

Put one `*.eval.ts` beside it. `defineEval(model, ...)` infers types, checks options at define time, and rejects set paths outside `data/train/`, `data/dev/` and `data/test/` (or `table` inside them) with `DEFINE_SET_FOLDER`.

Without `generate`, add JSONL files meeting `minSize` before step 4 (`DATA_SET_MISSING`). See [The eval file](/docs/build/evaluate-and-promote#the-eval-file).
::

::tutorial-step{title="Tune on dev"}

## Tune on dev

```sh
npx gpu-engine loop --log "starter"
npx gpu-engine loop --fail
npx gpu-engine loop --mark kept
```

`loop` runs the level 1 scan, locks `data.lock.json`, trains int6 QAT across all seeds, gates dev, writes `.gpu-engine/candidate.bin` and logs to `tries.jsonl`.

Use `--fail` for dev misses, `--mark kept` or `dropped` to mark the last try, and `npx gpu-engine inspect "<text>"` for one input. After editing a generator (`DATA_GENERATOR_CHANGED`), run `npx gpu-engine loop --regenerate train` (`dev` or `train,dev`). None read `data/test/`. See [Train and tune](/docs/build/train-and-tune).
::

::tutorial-step{title="Promote and verify"}

## Promote and verify

```sh
npx gpu-engine promote
npx gpu-engine promote --verify
```

`promote` is the only command that reads `data/test/`. It checks dev floors, budgets and data hashes first, reading nothing if any fail. It logs the read in `reads.jsonl`, mutes package output, gates test, scans output and committed files for test inputs, and writes `weights/<name>.bin`, `src/weights.ts`, `gate.json`, `report.json`, `MODEL_CARD.md` and `RESULTS.md`.

`promote --verify` checks the promotion in CI without reading test data. Run `npx gpu-engine promote --seal` for [level 3 sealing](/docs/build/evaluate-and-promote#level-3-sealing).
::

::tutorial-step{title="Check backend parity"}

## Check backend parity

```sh
npm install --save-dev webgpu@^0.6.2
npx gpu-engine parity
```

On Linux without a GPU, install `mesa-vulkan-drivers` (Mesa lavapipe). `parity` checks trainer vs CPU (bitwise identical) and CPU vs WGSL on dev and four edge fixtures within `eval.parity.tolerance`, then updates `parity.json` and `MODEL_CARD.md`. Never reads `data/test/`. See [Parity and ship](/docs/build/parity-and-ship).
::

::tutorial-step{title="Build, load and run the model"}

## Build, load and run the model

```sh
npm run build
npx gpu-engine doctor
```

`npm run build` runs `gpu-engine build`, writing zero-dependency `dist/index.mjs` and `dist/index.d.mts`. Run `doctor` for ship checks and rebuild after every `promote`.

Pack and install ([Use a model in an app](/docs/build/use-in-an-app)):

```sh
npm pack                                   # in my-model: my-model-0.0.0.tgz
cd ../my-app && npm install ../my-model/my-model-0.0.0.tgz
```

```ts
import { load } from 'my-model'

const model = await load({ backend: 'cpu' })
const [error, result] = await model.run('Ana bought 3 pens') // { count: 3, item: 'pens' }
if (error) console.error(error.code, error.fix)
await model.destroy()
```

Or load `weights/<name>.bin` (or `.gpu-engine/candidate.bin`) with `backend` set to `'auto'`, `'webgpu'` or `'cpu'`. `run` returns `[error, data]` and never throws ([Run a model](/docs/build/run-a-model)):

```ts
import { readFile } from 'node:fs/promises'
import { loadModel } from 'gpu-engine'
import definition from './my-model.model.ts'

const model = await loadModel(await readFile('weights/my-model.bin'), { backend: 'auto', definition })
const [error, tags] = await model.run('call me tomorrow at 5pm')
console.log(error ?? tags, model.inspect())
await model.destroy()
```

::
