<h1>
  <img src="./.github/assets/banner.svg" alt="gpu-engine: small neural networks you train from scratch and run locally" width="100%">
</h1>

## What it is

Define a small neural network in TypeScript, train it on a laptop in seconds to minutes, and ship the weights inside your own code. Models weigh a few kilobytes to 1 MB. They read short text, tag tokens or score the input, and your plain code decodes the result.

- **No pretrained models or cloud.** List the layers explicitly and train on your own data.
- **One int6 weights file.** Run it on WebGPU with WGSL in browsers, or fall back to CPU in Node and servers, with zero runtime dependencies.
- **A sealed test set.** Tune on dev data while the test set stays locked until final evaluation.
- **Release checks.** Confirm trainer, CPU, and WGSL match, and enforce size budgets.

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
