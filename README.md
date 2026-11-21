# gpu-engine

Build, tune and ship tiny models for the browser and Node.

Status: private, experimental, nothing is implemented yet. [SPEC.md](./SPEC.md) describes what will be built.

## What it is

gpu-engine is a framework for small models trained from scratch: a few kilobytes to about 1 MB of weights, trained in seconds to minutes on a laptop. A model reads short text, tags its tokens or scores the whole input, and your own plain code turns that into a typed result. The shipped model runs on WebGPU with hand-written WGSL, falls back to the CPU in Node and on servers, and has no runtime dependencies.

The package has two parts. A model kit gives you a shared featurizer, a short catalog of layers, a trainer with int6 quantization and a weights format. A workflow harness takes a model from definition to release: datasets, a tune loop, an evaluation gate with a sealed test set, parity checks between backends and package checks before you ship.

## The idea in one example

This is a sketch of the planned API. None of it runs yet.

```ts
// my-model.model.ts
import { defineModel, features as f, layers as l, int6 } from 'gpu-engine'

export default defineModel({
  name: 'my-model',
  input: f.tokens({ max: 64, rows: [f.shape(), f.hash({ buckets: 128, k: 2 })] }),
  net: [l.embed(20), l.conv({ taps: 3 }), l.biScan(20), l.dense(20, 'relu')],
  head: { kind: 'tag', labels: ['start', 'inside', 'none'] },
  quant: int6({ qatFrom: 0.7 }),
  budgets: { brotliBytes: 5_000, macsPerToken: 3_200 },
})
```

## Develop

```sh
pnpm install
pnpm check       # format and lint
pnpm typecheck
pnpm test
pnpm validate    # build and check the packed package
```

## License

[MIT](./LICENSE)
