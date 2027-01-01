# Use a model in an app

A model package made by `gpu-engine new` ships one file an app imports: `dist/index.mjs`, written by `npm run build` (`gpu-engine build`, [cli.md](./cli.md#build)). It holds the promoted weights, the gpu-engine runtime (minified) and your decode step, imports nothing, and starts with a comment carrying the MIT notices of the code it bundles. `dist/index.d.mts` declares its exports. The model package has no `dependencies`, and the app needs none for the model.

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

The shipped entry is the package's own `src/index.ts`, so you can change what it exports. It runs weights of any `tag` or `pooled` model; `retrieve` weights need a package built from a `retrieve` model, and return `RUN_HEAD_MISSING` in any other. The one `new` writes exports:

| Export        | What it is                                                                                                                         |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `load`        | `load({ backend, gpu?, device? })`: loads the promoted weights once (a `retrieve` model also encodes its table) and never rejects  |
| `LoadOptions` | `backend` (`'cpu'`, `'webgpu'` or `'auto'`, required), optional `device` (an existing `GPUDevice`) or `gpu` (a WebGPU entry point) |
| `Loaded`      | `run(text)`, `inspect()` and `destroy()`                                                                                           |
| `Result`      | what your decode step returns, the `result` of a `run`                                                                             |

- `run(text)` never throws. It returns `[error, undefined]` or `[undefined, result]`, where `error` is `{ code, message, why, fix }` with a run code (`RUN_*` or `WEIGHTS_*`, [runtime.md](./runtime.md#results)). A model that failed to load returns its load error from every `run`, and `inspect().reason` names it.
- Load once and keep the model: loading decodes the weights and, on WebGPU, compiles the pipelines on the supplied device or opens one if needed. Runs may overlap, so `Promise.all(inputs.map((text) => model.run(text)))` works.
- Text longer than the model's `input.max` tokens (`inspect().inputMax`) runs on its first `max` tokens; the rest get no output.
- `await model.destroy()` when the model is no longer needed, such as when a component that loaded it unmounts. It waits for the runs already called and frees the model's WebGPU buffers. It destroys the device only if the model opened it; the app still owns any device it passed. It never rejects, and every later `run` returns `RUN_MODEL_DESTROYED`.

## Pick a backend

There is no default backend: `load` needs one.

| `backend`  | Runs on                                                                                                                                                                             |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `'cpu'`    | The CPU, everywhere. The v0.1 runtime                                                                                                                                               |
| `'webgpu'` | WebGPU, experimental. Uses `device` if supplied; otherwise finds an adapter through `gpu` or `navigator.gpu`. If neither path is available, `run` returns `RUN_BACKEND_UNAVAILABLE` |
| `'auto'`   | The CPU or WebGPU by the rules in [runtime.md](./runtime.md#backends). For every model trained so far that is the CPU, without opening a device, as `inspect().reason` says         |

WebGPU results so far come from a software adapter (llvmpipe) through Dawn in Node, and from one real GPU in a real browser: Chrome on an Apple M1 matched the CPU within 5.72e-6, with the CPU 6 to 14 times faster per run on these small models ([measurement](./measurements/real-gpu-2026-11-22.md)). Use `'cpu'` unless you are measuring WebGPU on your devices.

## A bundler app

Vite, webpack, esbuild and other bundlers take `dist/index.mjs` as it is: it imports nothing, touches no WebGPU global at import time and needs no plugin. Import `load` where the model is first needed. The module carries its weights, so they are part of your bundle; `npm run build` prints its bytes and Brotli bytes, and the eval's `ship.brotliBytes` caps them (`SHIP_SIZE_EXCEEDED`).

The `gpu-engine` package itself, and `gpu-engine/month-range`, load their WebGPU code with a dynamic `import()`, so an app that stays on the CPU never downloads it. Rollup cannot split an IIFE or UMD build into chunks: set `output.inlineDynamicImports: true` there.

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

The `[error, result]` pair is plain data, so it crosses `postMessage` as it is. Browsers expose `navigator.gpu` in dedicated workers too, so `'webgpu'` works there where it works on the page.

## Browser support

- The module is ES2023 (it uses `Array.prototype.toSorted`): Chrome and Edge 110, Firefox 115, Safari 16 or later, and every bundler that targets them. Code you add to `src/` sets its own floor.
- WebGPU needs `navigator.gpu`, which only some browsers expose, on some systems and only in secure contexts (HTTPS or localhost). Where it is missing, `'cpu'` still runs and `'auto'` falls back to the CPU.

## TypeScript

`dist/index.d.mts` declares every export with every type it uses, gpu-engine's types included, so an app that installs only the model package typechecks with `strict` and `skipLibCheck: false`. The declarations name no WebGPU or DOM type (the `gpu` option is typed by its one method, `requestAdapter`), so a Node app with `lib: ["es2023"]` and no `@webgpu/types` typechecks too.
