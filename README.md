<h1>
  <img src="https://gpu-engine.dev/banner.svg" alt="gpu-engine: small neural networks you train from scratch and run locally" width="100%">
</h1>

gpu-engine is a TypeScript library for tiny models you define, train and ship yourself. You list the layers of a small neural network in a model file, train it on your own data on a laptop in seconds to minutes, tune it against a dev set while a sealed test set stays locked until promotion, and ship the int6 weights (a few kilobytes up to about 1 MB) inside your own package, which runs on the CPU or WebGPU with zero runtime dependencies. A model reads short text and tags its tokens, labels or scores the whole input, or ranks the rows of a table; your own plain code turns that into a result. The API is low-level and written for coding agents: `net` is always an explicit list, and there are no presets. [SPEC.md](./SPEC.md) is the source of truth.

## Requirements

- Node 24 or later for the CLI and the harness (training, the dev loop, promote, build).
- A built model package is one ES2023 module with no imports. It runs in Node and in browsers with ES2023 (Chrome 110, Firefox 115, Safari 16 or later), in pages and in workers.
- The CPU is the v0.1 runtime. WebGPU is experimental: it runs where `navigator.gpu` exists, or in Node with the `webgpu` package, and `backend: 'auto'` picks the CPU for every model trained so far ([runtime.md](./docs/runtime.md#the-threshold)).

## Quick start

```sh
npx gpu-engine@latest new my-model --head tag   # a model package with a tag head
cd my-model
npm install
npx gpu-engine doctor                    # static checks, each finding with its fix
npx gpu-engine loop --log "starter"      # generate data, train, print the dev table, log the try
npx gpu-engine promote                   # the one command that reads the test set
npm run build                            # gpu-engine build: dist/index.mjs and dist/index.d.mts
```

gpu-engine is not on npm yet. Until the first release, pack it from a checkout and install the tarball instead of the first three lines:

```sh
git clone https://github.com/onmax/gpu-engine && cd gpu-engine
pnpm install && pnpm pack --pack-destination ..   # writes ../gpu-engine-0.0.0.tgz
cd ..
npx --package "$PWD/gpu-engine-0.0.0.tgz" gpu-engine new my-model --head tag
cd my-model
npm install --save-dev ../gpu-engine-0.0.0.tgz
```

The package holds the model file, the eval file (data generators, training options, a rule baseline, the gate), `src/decode.ts` and an `AGENTS.md` for the agent that tunes it. The model file of the tag starter:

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

`loop` trains it and prints the dev table: the model, the rule baseline, and the oracle (the gold run through your decode step):

```
dev             main (120)
model                0.750
baseline rules       0.375
oracle               1.000
```

The starter leaves room to tune: part of its data needs words farther away than `conv` reaches, as the package's `SPEC.md` says. Change one thing, run `loop` again and keep the change or revert it; the [skill](./skills/gpu-engine/SKILL.md) is the tuning guide. To train on rows you already have, see [data.md](./docs/data.md).

## Use it in an app

`npm run build` writes `dist/index.mjs` with the runtime, the weights and your decode step, and its types in `dist/index.d.mts`. Pack the model package and install it in the app:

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

`run` never throws: it returns `[error, undefined]` or `[undefined, result]`. [apps.md](./docs/apps.md) covers bundlers, Node with WebGPU, workers and browser support.

## Status

- Not on npm yet; the package is private at version 0.0.0.
- Three examples are promoted, each with parity on a software adapter (llvmpipe) and a report CI verifies. On their test sets: [examples/tag](./examples/tag/RESULTS.md) 0.418 against 0.093 for its rule baseline (the second attempt; [both attempts](./examples/tag/SPEC.md#attempt-2)), [examples/pooled](./examples/pooled/RESULTS.md) 0.688 against 0.521, [examples/retrieve](./examples/retrieve/RESULTS.md) 0.877 against 0.610.
- The WGSL tests, `parity` and the `auto` threshold ran on a software adapter (llvmpipe) through Dawn in Node. One real GPU in a real browser: [examples/browser-demo](./examples/browser-demo) in Chrome 155 on an Apple M1 (Metal 3) matched the CPU within 5.72e-6 and decoded the same on 40 of 40 dev inputs ([measurement](./docs/measurements/real-gpu-2026-11-22.md)); Safari 17.4 has no WebGPU. The `auto` threshold is a placeholder until someone measures real devices ([measurements](./docs/measurements/auto-threshold.md)).
- Level 3 of the sealed test set is built and tested but not switched on for an example.

## Docs

The [site](https://gpu-engine.dev) has guides and a playground. The library docs ship in the package:

- [Skill](./skills/gpu-engine/SKILL.md): starting layouts, tuning, the agent rules
- [Data](./docs/data.md): bring your own rows, groups, vocab, splitting, the lock
- [Apps](./docs/apps.md): use a built model in a bundler app, Node, a worker or a browser
- [Layers](./docs/layers.md): what each layer costs and when it helps
- [Harness](./docs/harness.md): the model package, loop, gate, promote, verify, parity, ship
- [CLI](./docs/cli.md): every command and flag
- [Runtime](./docs/runtime.md): `loadModel`, backends and the `auto` rule
- [Sealed test set](./docs/sealed-test-set.md): the three levels and what level 3 trusts
- [Weights format](./docs/weights-format.md): the byte layout, for exporters
- [Diagnostics](./docs/diagnostics.md): every code with its fix
- [llms.txt](./llms.txt): the same index for agents

## Develop

```sh
pnpm install
pnpm check            # format and lint
pnpm typecheck
pnpm test
pnpm test:gpu         # WGSL tests; needs a WebGPU adapter (lavapipe works)
pnpm validate         # build and check the packed package
pnpm milestones       # one pass or fail line per milestone
pnpm examples         # retrain the playground examples
```

The site's playground runs [examples/recipe-quantities](./examples/recipe-quantities) and [examples/command-search](./examples/command-search) on the CPU through [playground/render.ts](./playground/render.ts).

## License

[MIT](./LICENSE)
