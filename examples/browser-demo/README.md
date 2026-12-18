# browser-demo

A static page that runs the promoted [tag](../tag) and [retrieve](../retrieve) models in a browser, on the CPU and on WebGPU, and compares them. Use it to check CPU and WGSL parity on a real GPU, which `gpu-engine parity` cannot do from Node.

It loads each model twice (`backend: 'cpu'` and `backend: 'webgpu'` with `navigator.gpu`), runs 20 fixed inputs from each example's dev set through both ([src/inputs.ts](./src/inputs.ts); never a test row), and shows:

- the adapter (`adapter.info` vendor, architecture and description) and `navigator.userAgent`; each WebGPU load opens its device on a fresh adapter, each model names the adapter of its built package and of its logits load, and when the devices ran on different adapters the page says so instead of naming one;
- each input's decoded result on both backends, side by side, from each example's built package;
- the largest logit difference per model (for the retrieve model, the score of every table row) against the example's parity tolerance, and the decoded results that differ;
- load time, first run, and the median and total of 100 timed runs per backend, of the built package; a timed run that returns an error is not timed, counts in `failed`, and its error is listed;
- pass or fail per model: every decoded result the same, no run returning an error (timed runs included), and the largest difference within the tolerance.

The decoded results come from the examples' built packages: the page imports `unit-phrases` and `command-lookup`, workspace links to `examples/tag` and `examples/retrieve`, whose `exports` name the `dist/index.mjs` that `gpu-engine build` writes. That is the module an app imports. Their `run` returns a tag model's labels, not its logits, so the page also loads each model with the library's internal `loadModel` and `runLogits`, the function `gpu-engine parity` compares with, on the weights and table the package bundles, for the logits and the head output.

## Run it

```sh
pnpm build                     # at the repository root: the examples' decode steps import the built gpu-engine
cd examples/browser-demo
node build.ts                  # gpu-engine build in examples/tag and examples/retrieve, then dist/page.mjs
node serve.ts --port 4870      # serves this folder on 127.0.0.1
```

Open `http://127.0.0.1:4870/` in a browser with WebGPU. `127.0.0.1` is a secure context, so `navigator.gpu` exists there; an address on another machine is not, unless it is served over HTTPS. `serve.ts` also makes the page cross-origin isolated, so `performance.now` ticks in microseconds rather than 0.1 ms.

To copy the static page to another machine, take `index.html`, `serve.ts` and `dist/page.mjs`; `serve.ts` needs only Node 24.

## Read the result

The whole result is one JSON object:

- `window.result` in the page;
- the Copy JSON button;
- with `?report` in the URL, the page POSTs it to `/result`, and `serve.ts` writes it to `dist/result.json` (or `--out <file>`) and prints it. This reads back a run from a browser you cannot script, such as Safari opened with `open -a Safari 'http://127.0.0.1:4870/?report'`.

`pass` is true when both models pass. A browser without WebGPU still runs the CPU side and fails with `no WebGPU entry point (navigator.gpu is missing)`.

## Tests

`test/examples/browser-demo.test.ts` runs the page's logic in Node on the CPU backend with the examples' entries bundled by the bundler of `gpu-engine build`, checks that every input is a dev input, that every decoded result comes from the built package, and that it equals what the example's source entry returns. `pnpm test:gpu` runs it on both backends with Dawn (`test/gpu/browser-demo.test.ts`).

## Measured

[docs/measurements/real-gpu-2026-11-22.md](../../docs/measurements/real-gpu-2026-11-22.md): Chrome 155 on an Apple M1 (Metal 3) passed both models, largest difference 1.91e-6 (tag) and 5.72e-6 (retrieve), no decoded result differing, both before and after the page decoded through the built packages. Safari 17.4 has no WebGPU.
