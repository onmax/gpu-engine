---
title: Use a model in an app
description: Install a built model package, load and run it with an explicit backend, and use it from bundlers, Node, workers and TypeScript.
navigation.order: 8
icon: i-lucide-app-window
---

`npm run build` (`gpu-engine build`, [CLI](/docs/reference/cli#gpu-engine-build)) writes `dist/index.mjs` (promoted weights, minified runtime, your decode step, MIT notices, zero imports) and `dist/index.d.mts`, with no `dependencies`. Rebuild after every `promote`, or `doctor` reports `SHIP_BUILD_STALE`.

## Install it in the app

The model package sets `"private": true`. Pack and install the tarball, or add it as a monorepo workspace dependency:

```sh
npm run build && npm pack                  # in the model package: my-model-0.0.0.tgz
cd ../my-app && npm install ../my-model/my-model-0.0.0.tgz
```

Importing `my-model` resolves `dist/index.mjs` and its types through `exports`.

## Load and run

```ts
import { load } from 'my-model'
import type { Result } from 'my-model'

const model = await load({ backend: 'cpu' })
const [error, result] = await model.run('Ana bought 3 pens')
if (error) console.error(error.code, error.message, error.fix)
else console.log(result satisfies Result) // { count: 3, item: 'pens' }
model.inspect() // { backend: 'cpu', reason, bytes, macs, inputMax: 16, head: 'tag' }
await model.destroy()
```

The built entry comes from `src/index.ts`, which you can edit. By default it exports:

| Export        | Meaning                                                                             |
| ------------- | ----------------------------------------------------------------------------------- |
| `load`        | `load({ backend, gpu? })`: loads weights (and `retrieve` table) once; never rejects |
| `LoadOptions` | Required `backend` (`'cpu'`, `'webgpu'`, `'auto'`) and optional `gpu`               |
| `Loaded`      | `run(text)`, `inspect()` and `destroy()`                                            |
| `Result`      | Return type of your decode step                                                     |

- `run(text)` never throws. It returns `[error, undefined]` or `[undefined, result]` with `RUN_*` or `WEIGHTS_*` errors ([Run a model](/docs/build/run-a-model#non-throwing-error-data-results)). Load failures return on every `run` and appear in `inspect().reason`.
- Load once and reuse the handle. Concurrent `Promise.all` runs work.
- Inputs longer than `inspect().inputMax` run on the first `max` tokens only.
- Call `await model.destroy()` when done to free WebGPU buffers and the device after active runs finish. It never rejects, and later runs return `RUN_MODEL_DESTROYED`.

## Pick a backend

`load` has no default backend.

| `backend`  | Runs on                                                                                                                                          |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `'cpu'`    | CPU everywhere; the v0.1 runtime                                                                                                                 |
| `'webgpu'` | Experimental; returns `RUN_BACKEND_UNAVAILABLE` without `navigator.gpu`, `gpu` or an adapter                                                     |
| `'auto'`   | Per [Run a model](/docs/build/run-a-model#backend-selection-and-availability); picks CPU without opening a device for every model trained so far |

WebGPU results so far come from a software adapter (llvmpipe) through Dawn in Node and one real GPU in a real browser: Chrome on an Apple M1 matched the CPU within 5.72e-6, with the CPU 6 to 14 times faster per run ([the browser demo](/docs/build/parity-and-ship#the-browser-demo)). Use `'cpu'` unless you are measuring WebGPU on your devices.

## A bundler app

Vite, webpack, esbuild and other bundlers load `dist/index.mjs` without plugins. It imports nothing and touches no WebGPU global at import time. `npm run build` prints raw and Brotli bytes, and `ship.brotliBytes` caps them (`SHIP_SIZE_EXCEEDED`).

## Node

CPU runs as above. For WebGPU in Node, install `webgpu@^0.6.2` (0.3.8 crashes) and pass `create([])`:

```ts
import { create } from 'webgpu'
import { load } from 'my-model'

const gpu = create([]) // keep this referenced while the model lives
const model = await load({ backend: 'webgpu', gpu })
```

On Linux without a GPU, `apt-get install mesa-vulkan-drivers` gives the lavapipe software adapter (`llvmpipe` in `inspect().reason`).

## A worker

CPU runs block synchronously between awaits. Use a module worker for long or batched inputs:

```ts
// model-worker.ts
import { load } from 'my-model'

// Not awaited here: a message that arrives before onmessage is set can be lost.
const loading = load({ backend: 'cpu' })
self.onmessage = async (event: MessageEvent<string>) => {
  const model = await loading
  self.postMessage(await model.run(event.data))
}
```

```ts
// main thread
const worker = new Worker(new URL('./model-worker.ts', import.meta.url), { type: 'module' })
worker.onmessage = (event) => {
  const [error, result] = event.data
}
worker.postMessage('Ana bought 3 pens')
```

`[error, result]` crosses `postMessage` directly, and dedicated workers expose `navigator.gpu`.

## Browser support

- ES2023 (`Array.prototype.toSorted`): Chrome and Edge 110+, Firefox 115+, Safari 16+ (plus your `src/` code).
- WebGPU needs `navigator.gpu` in HTTPS or localhost. Safari 17.4 has none, so `'cpu'` runs and `'auto'` falls back to CPU.

## TypeScript

`dist/index.d.mts` declares every exported type, gpu-engine's included, so apps pass `strict` and `skipLibCheck: false`. It names no WebGPU or DOM types (`gpu` only needs `requestAdapter`), so Node apps with `lib: ["es2023"]` and no `@webgpu/types` typecheck too.
