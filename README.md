<h1>
  <img src="https://gpu-engine.dev/banner.svg" alt="gpu-engine: small neural networks you train from scratch and run locally" width="100%">
</h1>

[![npm version](https://comark-ui.onmax.me/badge.svg?source=npm-version&package=gpu-engine&icon=npm)](https://www.npmjs.com/package/gpu-engine)
[![npm downloads](https://comark-ui.onmax.me/badge.svg?source=npm-downloads&package=gpu-engine&period=month&icon=npm)](https://www.npmjs.com/package/gpu-engine)
[![license: MIT](https://comark-ui.onmax.me/badge.svg?label=license&value=MIT)](./LICENSE)
[![docs](https://comark-ui.onmax.me/badge.svg?label=docs&value=gpu-engine.dev)](https://gpu-engine.dev)

Train tiny text models on your own data in TypeScript, on a laptop, in seconds to minutes. Each one ships as a single module with int6 weights and no dependencies, and runs on the CPU or WebGPU. A model tags tokens (`tag`), labels or scores an input (`pooled`), or ranks table rows (`retrieve`), and your own code turns that into a result. You tune against a dev set, and only `promote` reads the sealed test set. The API is low-level and written for coding agents: you list every layer in `net`, with no presets.

[gpu-engine.dev](https://gpu-engine.dev) · [Quick start](https://gpu-engine.dev/docs/start/quick-start) · [Playground](https://gpu-engine.dev/playground) · [SPEC.md](./SPEC.md)

## Requirements

- Node 24 or later for the CLI and harness.
- A built model package is one ES2023 module with no imports. It runs in Node, in workers, and in Chrome 110, Firefox 115 and Safari 16 or later.
- CPU is the v0.1 runtime. WebGPU is experimental (`navigator.gpu` in browsers, or `webgpu` in Node), and `backend: 'auto'` picks CPU for models trained so far ([runtime.md](./docs/runtime.md#the-threshold)).

## Quick start

```sh
npx gpu-engine@latest new my-model --head tag
cd my-model
npm install
npx gpu-engine doctor
npx gpu-engine loop --log "starter"
npx gpu-engine promote
npm run build
```

`new` creates a model package with the model file, eval file, `src/decode.ts` and an `AGENTS.md` for your coding agent. Here is the tag starter:

```ts
// The model: what it reads, its layers and its head. SPEC.md says what it is for; a change to that lands there first.
import { defineModel, features as f, heads as h, int6, layers as l } from 'gpu-engine'

export default defineModel({
  name: 'my-model',
  input: f.tokens({ max: 16, rows: [f.shape(), f.hash({ buckets: 256, k: 2 })] }),
  net: [l.embed({ size: 16 }), l.conv({ taps: 3 }), l.dense({ size: 16, activation: 'relu' })],
  head: h.tag({ labels: ['count', 'item', 'other'] }),
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 8_000, macsPerToken: 2_000 },
})
```

`loop` generates starter data, trains on it and scores dev against a rule baseline. Change one thing at a time and rerun `loop`. `promote` is the only command that reads the sealed test set. See [layers.md](./docs/layers.md#tuning) for tuning layouts and [data.md](./docs/data.md) to bring your own rows.

## Use it in an app

`npm run build` bundles the runtime, weights and `src/decode.ts` into `dist/index.mjs` and `dist/index.d.mts`. Pack it and install it in your app:

```sh
npm pack
cd ../my-app && npm install ../my-model/my-model-0.0.0.tgz
```

```ts
import { load } from 'my-model'

const model = await load({ backend: 'cpu' })
const [error, result] = await model.run('Ana bought 3 pens') // { count: 3, item: 'pens' }
if (error) console.error(error.code, error.fix)
await model.destroy()
```

`run` never throws. It returns `[error, undefined]` or `[undefined, result]`. See [apps.md](./docs/apps.md) for bundlers, workers and Node with WebGPU.

## Ready-made models

The package also includes trained models. Each has its own subpath, so your app loads only what it uses:

```ts
import { load, resolve } from 'gpu-engine/month-range'

const model = await load({ backend: 'cpu' })
const [error, result] = await model.run('last 6 months')
if (!error) resolve(result, { year: 2026, month: 12 }) // { start: { year: 2026, month: 7 }, end: { year: 2026, month: 12 } }
```

[models/month-range](./models/month-range/SPEC.md) parses short English phrases into month ranges.

## Status

Pre-release on npm (`0.0.x`), so the API can still change between releases.

Three examples are promoted, and CI verifies their reports: [tag](./examples/tag/RESULTS.md) (second attempt; [both attempts](./examples/tag/SPEC.md#attempt-2)), [pooled](./examples/pooled/RESULTS.md) and [retrieve](./examples/retrieve/RESULTS.md). CI checks that WebGPU matches the CPU on a software adapter (llvmpipe). Real GPU: not run. Real browser: not run.

Outside CI, tag and retrieve matched the CPU in Chrome 155 on an Apple M1 ([measurement](./docs/measurements/real-gpu-2026-11-22.md)). See [Status](https://gpu-engine.dev/docs/start/status) for exports, adapters and limits.

## Develop

```sh
pnpm install
pnpm check                                  # format and lint
pnpm typecheck
pnpm test
pnpm test:gpu                               # WGSL tests (needs a WebGPU adapter; lavapipe works)
pnpm validate                               # build and publint
pnpm milestones --require M1,M2,M3,M4,M5,M6 # run before pushing
pnpm leak                                   # banned-name check (needs GPU_ENGINE_LEAK_PATTERN)
```

## License

[MIT](./LICENSE)
