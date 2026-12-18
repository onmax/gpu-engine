---
title: Train tiny models in TypeScript
description: Train tiny int6 text models in TypeScript with your coding agent, score on a sealed test set, and ship one module with zero dependencies.
layout: home
seo.title: 'gpu-engine: Train your own tiny models in TypeScript'
---

::product-hero

# Train tiny models in TypeScript

Build a model for one text job with your coding agent, scored on a test set it never sees.

#agents

```text
Run npx gpu-engine@latest new my-model --head tag (or pooled, retrieve).
Then follow the AGENTS.md it writes and https://gpu-engine.dev/llms.txt.
Never open data/test/.
```

#humans

```sh
npx gpu-engine@latest new my-model --head tag
```

#links

- [Build a model](/docs/start/quick-start)
- [See what others built](/ecosystem)
  ::

## Build your own tiny model

`gpu-engine` runs in Node 24 with no Python. It covers three short-text tasks: tag each token (`tag`), label or score the whole input (`pooled`), or rank table rows (`retrieve`).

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

1. **Define.** `gpu-engine new` writes a model file, eval file, decode function and starter generators. List every layer in `net` and every budget yourself, with no presets.
2. **Tune on dev.** `npx gpu-engine loop --log "starter"` fills empty splits, trains int6 weights in seconds to minutes, and scores dev against your rule baseline. Make one change per try and never open `data/test/`.
3. **Promote once and build.** `npx gpu-engine promote` is the only command that reads `data/test/`. It logs the read, checks the gate and budgets, and writes weights. `npm run build` bundles weights, runtime and decode into `dist/index.mjs` with zero imports.

Follow the [Quick start](/docs/start/quick-start).

## A few kilobytes, scored against your rules

```ts [app.ts]
import { load } from 'unit-phrases'

const model = await load({ backend: 'cpu' })
const [error, result] = await model.run('12 kg to pounds')
// { amount: 12, from: 'kg', to: 'pounds' }
await model.destroy()
```

Built packages run locally with no network calls. Each example was promoted once per test set against a rule or overlap baseline:

| Example                                                      | Head       | Sealed test (model vs baseline)        | Brotli weights |
| ------------------------------------------------------------ | ---------- | -------------------------------------- | -------------- |
| `unit-phrases` (`12 kg to pounds` -> `{ amount, from, to }`) | `tag`      | 0.418 vs 0.093 (600 inputs, attempt 2) | 6,608 B        |
| `note-kind` (question, request or statement)                 | `pooled`   | 0.688 vs 0.521 (240 inputs)            | 2,090 B        |
| `command-lookup` (typed request -> command id)               | `retrieve` | 0.877 vs 0.610 (300 inputs)            | 12,870 B       |

Attempt 1 of `unit-phrases` lost to rules on test (0.530 vs 0.713 on 300 inputs), so attempt 2 used a fresh sealed test set.

## Inside a model package

::product-features

:::product-feature-item{title="Four layers, three heads" icon="i-lucide-layers" to="/docs/reference/layers"}
`embed`, `conv`, `biScan` and `dense` ship forward, backward, CPU and WGSL code for `tag`, `pooled` and `retrieve`.
:::

:::product-feature-item{title="Sealed test set" icon="i-lucide-lock" to="/docs/build/evaluate-and-promote"}
Only `promote` reads `data/test/`. It logs reads, never prints test rows, and levels 1 to 3 block tuning on test.
:::

:::product-feature-item{title="CPU and WebGPU" icon="i-lucide-cpu" to="/docs/build/run-a-model"}
One int6 weights file runs on CPU and WebGPU. `backend: 'auto'` picks CPU at these sizes.
:::

:::product-feature-item{title="Zero-dependency build" icon="i-lucide-package-check" to="/docs/build/use-in-an-app"}
`dist/index.mjs` and `dist/index.d.mts` ship with zero imports for browsers, workers and Node.
:::

:::product-feature-item{title="Starter or custom data" icon="i-lucide-database" to="/docs/build/bring-your-own-data"}
Use the starter generators, or put JSONL files in `data/train/`, `data/dev/` and `data/test/`.
:::

:::product-feature-item{title="Diagnostics with fixes" icon="i-lucide-alert-triangle" to="/docs/reference/diagnostics"}
`defineModel`, `defineEval` and `gpu-engine doctor` check shapes, budgets and splits with a code, why and fix.
:::

::

## See what others built

Browse [Ecosystem](/ecosystem) for tiny browser models, weight sizes, backends and demos. Try two models on the CPU in the [playground](/playground).

## Built for coding agents

`gpu-engine new` writes `AGENTS.md` with the five rules and `SPEC.md`. See [Rules for agents](/docs/start/agents), or read raw Markdown at [`/llms.txt`](/llms.txt), [`/llms-full.txt`](/llms-full.txt) and `/raw/<page>.md`.

Free under the MIT license for short text only, not images, audio or open-ended generation. See [Status](/docs/start/status) for exports and limits.
