# Runtime

The runtime loads a weights file and runs it on WebGPU or on the CPU. It lives in the `gpu-engine` entry, which imports no `node:` module, so it runs in browsers, workers and Node. [SPEC.md](../SPEC.md) section 9 is the normative text.

Measured so far: WebGPU parity was measured on a software adapter (Mesa llvmpipe through Dawn, the `webgpu` package, in Node), and the `auto` threshold on that adapter and on one GPU (apple metal-3, Apple M4, through Dawn in Node). One real GPU in a real browser: `examples/browser-demo` in Chrome 155 on an Apple M1 (Metal 3) matched the CPU within 5.72e-6 and decoded the same on every input ([measurement](./measurements/real-gpu-2026-11-22.md)). The threshold on other GPUs and in a real browser: not measured.

## Load and run

```ts
import { availability, loadModel } from 'gpu-engine'
import definition from './my-model.model.ts'

await availability({ definition }) // { backend, reason }: what 'auto' would pick, before the weights load
const model = await loadModel(weights, { backend: 'auto', definition })
const [error, tags] = await model.run('12 kg to pounds')
if (error) console.error(error.code, error.message, error.fix)
model.inspect() // { backend, reason, bytes, macs, inputMax?, head? }
await model.destroy() // when the model is no longer needed
```

`loadModel(weights, options)` never rejects, and `run` never throws. Both report failures as data.

| Option       | Required             | What it does                                                                                                                                                                                          |
| ------------ | -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `backend`    | yes                  | `'auto'`, `'webgpu'` or `'cpu'`. There is no default; anything else is `RUN_BACKEND_UNAVAILABLE`                                                                                                      |
| `definition` | no                   | The model definition the weights were trained from. It types the result (the head's labels type the tags or the class) and must hash to the file's hash, else `WEIGHTS_DEFINITION_MISMATCH`           |
| `gpu`        | no                   | A WebGPU entry point for hosts without `navigator.gpu`. In Node it is `create([])` from the `webgpu` package; keep it referenced while the model lives. Typed `GpuEntryPoint`                         |
| `device`     | no                   | A `GPUDevice` the app already opened, to share one device with the rest of the app. No adapter is requested, `gpu` and `navigator.gpu` are ignored, and `destroy()` leaves it open. Typed `GpuDevice` |
| `table`      | for `retrieve` heads | The `{ id, text }` rows the model scores against, encoded at load. Without it every `run` is `RUN_TABLE_MISSING`. Other heads ignore it                                                               |

`weights` is a `Uint8Array` or an `ArrayBuffer` in the [weights format](./weights-format.md). The file carries the definition, so nothing else is needed to run it.

A model that fails to load still resolves: every `run` returns the load error and `inspect().reason` names it.

## Results

`run(input)` returns `[error, undefined]` or `[undefined, data]`.

- `input` is a string or `{ text, flags }`, where `flags` maps each declared `features.flag({ name })` to one boolean per token of `tokenize(text)`. An input of any other shape, an undeclared flag or a flag list of the wrong length is `RUN_INPUT_INVALID`.
- Empty text runs and gives an empty result. Text longer than `input.max` tokens runs on its first `max` tokens; the tokens after them get no output.
- `tag` head: one label per kept token. `pooled` head: the label (class form) or the numbers (values form). `retrieve` head: one `{ id, score }` per table row, the highest score first, table order on a tie.
- `run(input, { limit: 10 })`, `retrieve` heads only, returns the first 10 entries of that same ranking, or every row when the table has fewer. Pass it when you read only the top few of a large table: the run still scores every row, but builds `limit` result objects instead of one per row. `limit` is a positive integer; any other value, or any `limit` on another head, is `RUN_INPUT_INVALID`. A non-finite score anywhere in the table is still `RUN_OUTPUT_NONFINITE`.
- Runs may overlap: `Promise.all(inputs.map((input) => model.run(input)))` gives each input the result it gets alone. On WebGPU the runs are submitted in call order, up to 16 submits at a time, and later ones wait; one that fails does not affect the others. The first run of a tick has a submit of its own. Short runs called after it in the same tick share submits and readbacks, so call `run` for all of them before you await any.
- The decode step is yours: turn this output into your result in plain code. A model package's `src/decode.ts` holds it, and its `src/index.ts` wraps `loadModel` and the decode into `load({ backend, gpu?, device? })` with `run(text)`.

An error is a diagnostic: `{ code, message, why, fix }`. Its type is `RunError`, whose `code` is a `RunCode`, one of the codes below; any other failure inside a run is `RUN_FAILED`, its message starting with the original code. Run-time codes:

| Code                          | When                                                                        |
| ----------------------------- | --------------------------------------------------------------------------- |
| `WEIGHTS_FORMAT_INVALID`      | The bytes are not a weights file                                            |
| `WEIGHTS_VERSION_UNSUPPORTED` | The file is from another format version                                     |
| `WEIGHTS_DEFINITION_MISMATCH` | The file does not match its own definition or the `definition` option       |
| `RUN_BACKEND_UNAVAILABLE`     | No or an unknown `backend`, or `'webgpu'` without an entry point or adapter |
| `RUN_GPU_FAILED`              | A device or pipeline failed at load, a validation error, a lost device      |
| `RUN_INPUT_INVALID`           | The input, its flags or `limit` is not valid for the model                  |
| `RUN_TABLE_MISSING`           | A `retrieve` model without a valid `table`                                  |
| `RUN_HEAD_MISSING`            | `retrieve` weights in a package built from a `tag` or `pooled` model        |
| `RUN_MODEL_DESTROYED`         | A `run` called after `destroy()`                                            |
| `RUN_OUTPUT_NONFINITE`        | A logit or a retrieve score is not finite, so the head does not decode it   |
| `RUN_FAILED`                  | Any other failure inside a backend                                          |

[diagnostics.md](./diagnostics.md) has the why and fix of each.

## Types

`gpu-engine` exports the types a model file, an eval file and an app use, by name: the definition and builder types, the eval types (`EvalDefinition`, `EvalInput`, `Example`, `TrainOptions`, ...) and the runtime types (`LoadOptions`, `Model`, `ModelInput`, `ModelOutput`, `RunOptions`, `RunResult`, `RunError`, `RunCode`, `Inspection`, `GpuEntryPoint`, `GpuDevice`, ...). The plan, weights file, training and harness file types (`ModelPlan`, `WeightsFile`, `Project`, `TriesRow`, `Report`, `ParityFile`, ...) come from `gpu-engine/harness`.

`GpuEntryPoint` is `{ requestAdapter(): Promise<object | null> }`, the one method the runtime calls on `navigator.gpu` or the `webgpu` package's `create([])`. `GpuDevice` is `{ queue: object; lost: Promise<object> }`, which every `GPUDevice` has. The declarations name no WebGPU or DOM type, so an app compiled with `lib: ["es2023"]`, no `@webgpu/types` and `skipLibCheck: false` typechecks against them.

## Destroy

`await model.destroy()` frees the model's WebGPU buffers once the runs already called have finished, and destroys the device if the model opened it. A device passed as `device` stays open for its owner. It never rejects, and a second call does nothing more. Every `run` called after it returns `RUN_MODEL_DESTROYED`; load the weights again to run the model. A CPU model holds no GPU resources, so `destroy()` frees what it kept of its previous run and ends its runs.

## Backends

| Request  | Runs on                                                                             |
| -------- | ----------------------------------------------------------------------------------- |
| `cpu`    | The CPU, always                                                                     |
| `webgpu` | WebGPU, or `RUN_BACKEND_UNAVAILABLE` without a device, an entry point or an adapter |
| `auto`   | The first rule below that applies                                                   |

For `auto`, `scoreMacs` is the number of retrieve table rows times the vector size, counted once per run even with a ranking limit. It is zero for other heads. `availability` has only the definition and uses zero, so a loaded retrieve model can choose WebGPU even when the definition alone predicts CPU. The per-token count in `inspect()` excludes scoring.

`auto` rules, in order:

1. No WebGPU device and no entry point (no valid `device`, no `gpu` option and no `navigator.gpu`): CPU.
2. `macsPerToken * input.max + scoreMacs < AUTO_WEBGPU_HARDWARE_MIN_MACS`: CPU, without requesting an adapter, since no run of this model can reach either [threshold](#the-threshold).
3. The entry point finds no adapter: CPU. A `device` skips this rule.
4. `macsPerToken * input.max + scoreMacs` is below the threshold of the adapter found (or the one the `device` came from): CPU, without opening a device.
5. The WebGPU code does not load, or the device or a pipeline fails to start: CPU.
6. Otherwise the model opens WebGPU and picks per run: the CPU when `macsPerToken * tokens + scoreMacs` is below that threshold, WebGPU from there.
7. The device has no memory for the buffers of a run of that length, or refuses them: CPU for that run and for later runs of a length that needs those buffers, whether they overlap or not. Shorter runs still use WebGPU.

With `gpu` or `navigator.gpu`, rules 3 to 6 wait for the first run of `AUTO_WEBGPU_HARDWARE_MIN_MACS` multiply-adds (`macsPerToken * tokens + scoreMacs`) or more, so an app that only makes runs below the threshold never requests an adapter or opens a device. That first long run waits for WebGPU to open, as do the long runs that start in the meantime; shorter runs never wait. It is tried once: if there is no adapter or WebGPU fails to start, the model stays on the CPU. With a `device`, every rule applies at load. To pay for the opening before the first real input, run a text of `input.max` tokens once.

`inspect()` returns the backend of the latest run (before any run, of the load, which is `cpu` with "WebGPU is not open yet" for a model that may open it later), the rule that chose it with its numbers, the byte length of the weights file, the multiply-adds per token, `inputMax`, the loaded definition's token limit (`input.max`), and `head`, its head kind (`tag`, `pooled` or `retrieve`); both are absent when loading failed. `availability({ definition, gpu?, device? })` answers what `auto` would choose for a model of that definition before its weights load: it applies rules 1 to 4, without opening a device. For every model trained here rule 2 applies, so it answers `cpu`, as `auto` runs it. When it answers `webgpu`, its reason names the token count from which a run reaches the threshold; shorter runs still use the CPU.

### The threshold

The threshold is a number of multiply-adds per run, and the adapter picks which of two applies (`src/runtime/auto.ts`):

| Constant                        |      Value | Applies to                                                                                                             | Measured on                                                                                                  |
| ------------------------------- | ---------: | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `AUTO_WEBGPU_MIN_MACS`          | 51,314,688 | A software adapter (`info.isFallbackAdapter`, or a name such as llvmpipe or SwiftShader) and an adapter without a name | A software adapter (llvmpipe) on a shared 4-core VM ([table](./measurements/auto-threshold.md))              |
| `AUTO_WEBGPU_HARDWARE_MIN_MACS` | 12,828,672 | Every other adapter                                                                                                    | One GPU, apple metal-3 (Apple M4), through Dawn in Node ([table](./measurements/auto-threshold-hardware.md)) |

`scripts/bench-threshold.ts` measured both. It runs tag models of widths 8 to 256 on inputs of 1 to 256 tokens through `loadModel` on both backends and takes the smallest count from which WebGPU won every measured cell. On the M4 that was 847,872, and the hardware threshold is 15.1 times that, because one GPU stands for all of them: at the threshold WebGPU was 4.9 to 16.6 times faster than the CPU, so a GPU up to 4.9 times slower next to the same CPU would still break even (modelled, not measured). Real browser: not run.

**For a one-off lookup, use `backend: 'cpu'`.** In the original routing benchmark on Apple M4 Metal with Node 24, a one-token query for the top 10 results from 8,192 rows of 4,096 values took 24 ms on CPU and 79 ms with `auto` opening WebGPU. Warm queries took 15.50 ms on CPU and 2.31 ms on WebGPU. At those rates, five more queries on the same loaded model recover the extra 55 ms, so `auto` pulls ahead on the sixth query. This estimate predates the CPU cache for identical limited queries and the smaller table uploads.

The runtime now uploads the table in 4 MiB chunks. In a separate comparison on the same M4 within one process, the median first query across 16 model openings per version fell from 29.6 to 22.2 ms. Warm queries still took about 2 ms. Startup varies with device and load. Real browser: not run.

What `auto` does not weigh:

- **Load time.** The threshold compares warm runs. The first run at or above the hardware threshold waits for WebGPU to open (the load does, with a `device`). Opening the device and compiling the pipelines took 7 to 10 ms with cached shaders and 94 to 659 ms with new ones, and 3.2 s in the worst load seen on a busy machine. A model at the threshold earns that back after up to about 120 full-length runs (about 570 for the worst load). For a model you run once, ask for `'cpu'`.
- **How fast this GPU is.** `auto` times nothing: its choice depends only on the adapter, the model, its table and the token count. On a GPU that is weak next to its CPU, WebGPU can be the slower one (modelled: up to 1.6 times the CPU's time on a GPU 8 times slower than the M4's). To find out on a device, load the model with `'cpu'` and with `'webgpu'`, time a few runs of each on different inputs, and ask for the faster one.
- **One long input among short ones.** The first long run opens a device, which stays open until `destroy()` even when every later run is short.
- **A lost device.** From then on every run at or above the threshold returns `RUN_GPU_FAILED`, while shorter ones still run on the CPU. Load the model again to recover.

Use `backend: 'webgpu'` or `'cpu'` when you know which one you want.

## WebGPU in Node

```ts
import { create } from 'webgpu'

const gpu = create([]) // keep this referenced while the model lives
const model = await loadModel(weights, { backend: 'webgpu', gpu, definition })
```

The `webgpu` package (pin `^0.6.2`; 0.3.8 crashes) is Dawn for Node. On Linux without a GPU it runs on Mesa lavapipe (`apt-get install mesa-vulkan-drivers`), the software adapter this repository's CI and measurements use. It is a devDependency only: a shipped model never depends on it.

## Sharing a device

An app that already uses WebGPU, for drawing or for another library, can run the model on the same `GPUDevice` instead of a second one:

```ts
const adapter = await navigator.gpu.requestAdapter()
const device = await adapter.requestDevice()
const model = await loadModel(weights, { backend: 'webgpu', device, definition })
// ... the rest of the app keeps using `device`
await model.destroy() // frees the model's buffers; `device` stays open
```

- The model never destroys a device it did not open, even when setup fails. Loss detected during setup gives `'webgpu'` a `RUN_GPU_FAILED` load error and makes `'auto'` fall back to the CPU. Loss after startup gives WebGPU runs `RUN_GPU_FAILED`.
- At load and in each run, the model captures its own validation, out-of-memory and internal errors. It pops every scope before awaiting, so the app's scopes keep their own errors.
- A value missing a `queue` object, a `lost` promise or any of the `createBuffer`, `createShaderModule`, `pushErrorScope` and `popErrorScope` methods is not a device: `'webgpu'` returns `RUN_BACKEND_UNAVAILABLE` naming it, and `'auto'` runs on the CPU.
- Run output still comes back to the CPU: `run` returns decoded results, not GPU buffers.

## What runs where

- The CPU featurizes every input, on both backends. WebGPU receives the feature rows; there is no second featurizer.
- The CPU backend calls `forward`, the same function the trainer calls, so trainer and CPU logits are bitwise equal.
- On the CPU a model keeps its previous run and recomputes only what the changed tokens reach, so an edit to a long text costs a part of a full run. The output is bitwise the same. It keeps at most 32 MiB, until `destroy()`; a run that would need more makes the whole pass.
- On WebGPU each op runs its own WGSL template, all passes in one command encoder, with one readback of the logits. Weights upload and pipelines compile once, when WebGPU opens: at load, or for `auto` without a `device` at the first long run. The weights are the same float32 array the CPU uses. WebGPU usually opens with buffers for at most 512 tokens. A large retrieve table can raise that capacity because the scratch buffer must hold one score per row. If device limits are unavailable or cannot confirm that the largest buffers fit, WebGPU tries `input.max` at opening. The first run that exceeds the opening capacity makes a larger set, which the model keeps until `destroy()`. When a set cannot be made, a `'webgpu'` run returns `RUN_GPU_FAILED`, `auto` uses the CPU, and the model does not try that set again until you load it again. Softmax, argmax and the decode stay on the CPU.
- A `retrieve` model encodes its table rows at load with the CPU forward pass and uploads the row vectors after the weights. A row whose text a live model with the same definition and weights already encoded may be copied instead, with the same bits, so loading again with a table that changed little usually takes less time while the old model is still referenced and not destroyed. A model with more than 1000 weights per table row always encodes its rows. There is nothing to configure. A model keeps the texts of its table in memory for this until `destroy()`.
- That encode runs in slices of about 5 ms and yields to other tasks between them, so a large table does not freeze the page. The table check before it does not yield. Models loaded together with the same weights and table encode it once: each load works on the same encode, so none depends on another one finishing.

`gpu-engine parity` checks a promoted model on both backends: trainer and CPU bitwise identical, CPU and WGSL within the eval's `parity.tolerance` with the same decoded result on every fixture. It writes `parity.json` with the adapter name. Parity runs in Node, so the model card always says the real browser run has not been done. On a software adapter (llvmpipe) `realGpu` is `"not run"`; on any other adapter it holds that adapter's CPU and WGSL result. See [harness.md](./harness.md#parity).
