<h1>
  <img src="./.github/assets/banner.svg" alt="gpu-engine: small neural networks you train from scratch and run locally" width="100%">
</h1>

## What it is

Define a small neural network in TypeScript, train it on a laptop in seconds to minutes, and ship the weights inside your own code. Models weigh a few kilobytes to 1 MB. They read short text, tag tokens or score the input, and your plain code decodes the result.

- **No pretrained models or cloud.** List the layers explicitly and train on your own data.
- **One int6 weights file.** Run it on WebGPU with WGSL in browsers, or on the CPU in Node and servers, with zero runtime dependencies.
- **A sealed test set.** Tune on dev data while the test set stays locked until promotion.
- **Release checks.** Trainer, CPU and WGSL must agree, and size budgets are enforced.

The API is low-level and written for coding agents: `net` is always an explicit list, and there are no presets. [SPEC.md](./SPEC.md) is the source of truth.

## Status

Not published to npm yet; the package is private. Install it from a tarball (below).

What works and is tested:

- The model kit: featurizer, the four layers (`embed`, `conv`, `biScan`, `dense`) and the three heads (`tag`, `pooled`, `retrieve`), each with a hand-written backward pass, a finite-difference gradient test, a CPU implementation and a WGSL template; the trainer with Adam, warm-up and cosine decay, int6 QAT, seeds and a time budget; the [weights format](./docs/weights-format.md).
- The runtime: `loadModel`, `run`, `inspect` and `availability` on the CPU and WebGPU, with the `auto` rule.
- The harness: `new`, `loop`, `promote` (with `--verify` and `--seal`), `parity`, `inspect` and `doctor`, the data checks, the dev-only tries log, the gate, the ship checks and the sealed test set at levels 1 to 3.

What ran only on a software adapter: every WebGPU result, the WGSL tests, `parity` and the `auto` threshold were measured on Mesa llvmpipe through Dawn (the `webgpu` package) in Node, on a shared 4-core VM. Real GPU: not run. Real browser: not run. The threshold (`AUTO_WEBGPU_MIN_MACS`) is a placeholder until someone measures real devices ([measurements](./docs/measurements/auto-threshold.md)).

Examples: [examples/tag](./examples/tag) tags unit conversion phrases. It is promoted, with parity on the software adapter (llvmpipe); its [RESULTS.md](./examples/tag/RESULTS.md) has the model, the rule baseline and the oracle on dev and test. On its test set, whose sentence frames and unit words train never saw, the model scores below the rule baseline (0.530 against 0.713), while it beats the baseline on dev (0.953 against 0.527).

Not done yet: the `pooled` and `retrieve` examples, and level 3 switched on for an example (it needs a repository secret).

## Quickstart

```sh
# build and pack gpu-engine
git clone https://github.com/onmax/gpu-engine && cd gpu-engine
pnpm install && pnpm build && pnpm pack --pack-destination ..
cd ..

# a model package with a tag head
node gpu-engine/dist/cli.mjs new my-model --head tag
cd my-model
npm install --save-dev ../gpu-engine-0.0.0.tgz

npx gpu-engine doctor                    # static checks, each finding with its fix
npx gpu-engine loop --log "starter"      # generate data, train, dev table, one row in tries.jsonl
npx gpu-engine promote                   # the one command that reads the test set
npm install --save-dev webgpu@^0.6.2     # a WebGPU adapter for parity (Linux: mesa-vulkan-drivers)
npx gpu-engine parity                    # trainer = CPU = WGSL on dev and edge inputs
npm run build                            # dist/index.mjs: runtime, weights and decode, no dependencies
```

Then in an app:

```ts
import { load } from 'my-model'

const model = await load({ backend: 'auto' })
const [error, result] = await model.run('Ana bought 3 pens') // { count: 3, item: 'pens' }
```

The package's `AGENTS.md` and `skills/gpu-engine/SKILL.md` tell a coding agent how to tune it.

## Docs

- [Skill](./skills/gpu-engine/SKILL.md): starting layouts, tuning, the agent rules
- [Layers](./docs/layers.md): what each layer costs and when it helps
- [Harness](./docs/harness.md): data, loop, gate, promote, verify, parity, ship
- [CLI](./docs/cli.md): every command and flag
- [Runtime](./docs/runtime.md): `loadModel`, backends and the `auto` rule
- [Sealed test set](./docs/sealed-test-set.md): the three levels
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
```

## License

[MIT](./LICENSE)
