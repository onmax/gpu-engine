---
title: Build, tune and ship tiny local models
description: Define small neural networks in TypeScript, train locally, gate on a sealed test set and run int6 weights on WebGPU or CPU with zero runtime dependencies.
layout: home
seo.title: Tiny local models in TypeScript
---

::product-hero
[Pre-release: M0 to M6 pass in CI; not on npm yet. WebGPU ran on llvmpipe in CI and on one real GPU in Chrome.](/docs/start/status)

# Build, tune and ship tiny local models

Define a small neural network in TypeScript, train it in seconds to minutes, and run the int6 weights on WebGPU or CPU with zero runtime dependencies.

- [Quick start](/docs/start/quick-start)
- [Open the playground](/playground)
  ::

> [!NOTE]
> gpu-engine is pre-release and not published on npm yet (`package.json` is marked `private: true`; install from a local tarball). All v1 milestones (M0 through M6) pass in CI: the seven commands `gpu-engine new`, `loop` (with `--fail`, `--mark` and `--regenerate`), `promote` (with `--verify`, `--seal` and `--scan`), `parity`, `inspect`, `doctor` and `build`, ship checks, all four layers and all three heads (`tag`, `pooled`, `retrieve`) work on CPU and WebGPU. The CPU is the v0.1 runtime and WebGPU is experimental. Every WebGPU test, `parity` run and the `auto` threshold ran on a software adapter (llvmpipe); one real GPU in a real browser (Chrome on an Apple M1) matched the CPU on the browser demo. See [Status](/docs/start/status).

## Write the model in TypeScript

A model file declares its token features, every layer in `net`, its head, quantization and budgets, each part with a builder that takes one options object. `defineModel` checks the layout at define time and throws a diagnostic with a fix if the layers violate a rule or exceed a budget.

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

## Four-stage pipeline

Every model runs as `featurize -> net (closed layer catalog) -> head -> decode`.

| Step        | Owner                                | Produces                                             |
| ----------- | ------------------------------------ | ---------------------------------------------------- |
| `featurize` | gpu-engine, from your `input` config | Feature row indices per token                        |
| `net`       | gpu-engine, from the closed catalog  | One hidden vector per token                          |
| `head`      | gpu-engine, from the head kinds      | Per-token tags, whole-input scores or table rankings |
| `decode`    | You, in plain code                   | Your typed domain result                             |

Decoding tags, scores or rankings into application data always stays in your own code. gpu-engine does not own `decode`.

## Core mechanics

::product-features

:::product-feature-item{title="Explicit layers, no presets" icon="i-lucide-layers" to="/docs/build/define-a-model"}
You list every layer in `net` from a closed catalog of four ops. Nothing hides the architecture behind defaults.
:::

:::product-feature-item{title="Sealed test set" icon="i-lucide-lock" to="/docs/build/evaluate-and-promote"}
`loop` tunes on dev data in under a minute. Only `promote` reads `data/test/`, logs the read count and checks the gate.
:::

:::product-feature-item{title="Shared int6 weights" icon="i-lucide-cpu" to="/docs/build/run-a-model"}
One versioned binary weights file runs on WebGPU with hand-written WGSL and on the CPU fallback, with zero runtime dependencies.
:::

::

## Built for coding agents

A coding agent directed by a developer is the primary user. This site exposes plain Markdown for agents:

- `/llms.txt` indexes every docs page, and `/llms-full.txt` bundles the entire site into one Markdown file.
- `/raw/<page>.md` serves any page as Markdown with its status notes intact.

`gpu-engine new` scaffolds an `AGENTS.md`, `SPEC.md` and a copy of `skills/gpu-engine/SKILL.md` in each new model package, and the packed library ships the skill, Markdown docs and `llms.txt`. Read [Rules for agents](/docs/start/agents).

## Milestones

| Milestone | Scope                                                                        | Status                                                                                                     |
| --------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| M0        | Repository skeleton, `SPEC.md`, `AGENTS.md`, public types                    | Done                                                                                                       |
| M1        | Model kit for `tag` on CPU: featurizer, layers, trainer, QAT, weights format | Done                                                                                                       |
| M2        | Harness: datasets, loop, gate, sealed test set, promote                      | Done (levels 1 to 3 including `promote --seal`)                                                            |
| M3        | WGSL runtime and parity                                                      | Done (Dawn over Mesa lavapipe in CI; one real GPU in Chrome, run by hand)                                  |
| M4        | Scaffold, skill, docs, a shipped package                                     | Done (`gpu-engine new` and `build`, shipped skill, docs and `llms.txt`; each starter runs in a second app) |
| M5        | `pooled` head                                                                | Done (`examples/pooled` promoted with parity on llvmpipe)                                                  |
| M6        | `retrieve` head                                                              | Done (`examples/retrieve` promoted with parity on llvmpipe)                                                |

See [Status](/docs/start/status) for every export, command, done criterion and open question.

Source: SPEC sections 1, 4, 5, 8, 12 and 15.
