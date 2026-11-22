---
title: Use a model in an app
description: Install a built model package in an app, load and run it, pick a backend, and use it from a bundler, Node, a worker and TypeScript.
navigation.order: 8
icon: i-lucide-app-window
---

> [!NOTE]
> The CPU is the v0.1 runtime and WebGPU is experimental. WebGPU ran on a software adapter (llvmpipe) in CI and on one real GPU in a real browser (Chrome on an Apple M1). See [Status](/docs/start/status).

A model package made by `gpu-engine new` ships one file an app imports: `dist/index.mjs`, written by `npm run build` (`gpu-engine build`, see the [CLI reference](/docs/reference/cli#gpu-engine-build)). It holds the promoted weights, the gpu-engine runtime (minified) and your decode step, imports nothing, and starts with a comment carrying the MIT notices of the code it bundles. `dist/index.d.mts` declares its exports. The model package has no `dependencies`, and the app needs none for the model.

Build after every `promote`: until then `dist/` holds the old weights, and `doctor` reports `SHIP_BUILD_STALE`.

## Install it in the app

The model package is `"private": true`, so it does not go to a registry as it is. Pack it and install the tarball:

```sh
npm run build && npm pack                  # in the model package: my-model-0.0.0.tgz
cd ../my-app && npm install ../my-model/my-model-0.0.0.tgz
```

In a monorepo, add it as a workspace dependency instead. Either way the app imports `my-model`, which resolves to `dist/index.mjs` and its types through the package's `exports`.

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

The shipped entry is the package's own `src/index.ts`, so you can change what it exports. The one `new` writes exports:

| Export        | What it is                                                                                                               |
| ------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `load`        | `load({ backend, gpu? })`: loads the promoted weights once (a `retrieve` model also encodes its table) and never rejects |
| `LoadOptions` | `backend` (`'cpu'`, `'webgpu'` or `'auto'`, required) and `gpu` (a WebGPU entry point where `navigator.gpu` is missing)  |
| `Loaded`      | `run(text)`, `inspect()` and `destroy()`                                                                                 |
| `Result`      | what your decode step returns, the `result` of a `run`                                                                   |

- `run(text)` never throws. It returns `[error, undefined]` or `[undefined, result]`, where `error` is `{ code, message, why, fix }` with a run code (`RUN_*` or `WEIGHTS_*`, see [Run a model](/docs/build/run-a-model#non-throwing-error-data-results)). A model that failed to load returns its load error from every `run`, and `inspect().reason` names it.
- Load once and keep the model: loading decodes the weights and, on WebGPU, opens a device and compiles the pipelines. Runs may overlap, so `Promise.all(inputs.map((text) => model.run(text)))` works.
- Text longer than the model's `input.max` tokens (`inspect().inputMax`) runs on its first `max` tokens; the rest get no output.
- `await model.destroy()` when the model is no longer needed, such as when a component that loaded it unmounts. It frees the WebGPU buffers and device once the runs already called finish, never rejects, and every later `run` returns `RUN_MODEL_DESTROYED`. On the CPU it frees nothing but still ends the model's runs.

## Pick a backend

There is no default backend: `load` needs one.

| `backend`  | Runs on                                                                                                                                                                                                           |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `'cpu'`    | The CPU, everywhere. The v0.1 runtime                                                                                                                                                                             |
| `'webgpu'` | WebGPU, experimental. Without `navigator.gpu` (or the `gpu` option) or an adapter, every `run` returns `RUN_BACKEND_UNAVAILABLE`                                                                                  |
| `'auto'`   | The CPU or WebGPU by the rules in [Run a model](/docs/build/run-a-model#backend-selection-and-availability). For every model trained so far that is the CPU, without opening a device, as `inspect().reason` says |

WebGPU results so far come from a software adapter (llvmpipe) through Dawn in Node, and from one real GPU in a real browser: Chrome on an Apple M1 matched the CPU within 5.72e-6, with the CPU 6 to 14 times faster per run on these small models ([the browser demo](/docs/build/parity-and-ship#the-browser-demo)). Use `'cpu'` unless you are measuring WebGPU on your devices.

## A bundler app

Vite, webpack, esbuild and other bundlers take `dist/index.mjs` as it is: it imports nothing, touches no WebGPU global at import time and needs no plugin. Import `load` where the model is first needed. The module carries its weights, so they are part of your bundle; `npm run build` prints its bytes and Brotli bytes, and the eval's `ship.brotliBytes` caps them (`SHIP_SIZE_EXCEEDED`).

## Node

On the CPU, import and load as above. For WebGPU in Node, install the `webgpu` package (Dawn; pin `^0.6.2`, since 0.3.8 crashes) in the app and pass its entry point:

```ts
import { create } from 'webgpu'
import { load } from 'my-model'

const gpu = create([]) // keep this referenced while the model lives
const model = await load({ backend: 'webgpu', gpu })
```

On Linux without a GPU it needs a Vulkan driver: `apt-get install mesa-vulkan-drivers` gives the lavapipe software adapter, which `inspect().reason` names as llvmpipe.

## A worker

A run is synchronous CPU work between awaits, so a long input or many inputs can hold the main thread. Load the model in a module worker and send it text:

```ts
// model-worker.ts
import { load } from 'my-model'

const model = await load({ backend: 'cpu' })
self.onmessage = async (event: MessageEvent<string>) => {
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

The `[error, result]` pair is plain data, so it crosses `postMessage` as it is. Browsers expose `navigator.gpu` in dedicated workers too, so `'webgpu'` works there where it works on the page.

## Browser support

- The module is ES2023 (it uses `Array.prototype.toSorted`): Chrome and Edge 110, Firefox 115, Safari 16 or later, and every bundler that targets them. Code you add to `src/` sets its own floor.
- WebGPU needs `navigator.gpu`, which only some browsers expose, on some systems and only in secure contexts (HTTPS or localhost). Safari 17.4 has none. Where it is missing, `'cpu'` still runs and `'auto'` falls back to the CPU.

## TypeScript

`dist/index.d.mts` declares every export with every type it uses, gpu-engine's types included, so an app that installs only the model package typechecks with `strict` and `skipLibCheck: false`. The declarations name no WebGPU or DOM type (the `gpu` option is typed by its one method, `requestAdapter`), so a Node app with `lib: ["es2023"]` and no `@webgpu/types` typechecks too.

Source: SPEC sections 6, 9, 11 and 15.
