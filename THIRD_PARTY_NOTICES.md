# Third-party notices

Code copied or closely adapted from other projects is listed here with its project, author, licence, the file it went into and what was taken. Ideas taken without code are credited in SPEC.md section 13 and need no entry.

Both projects below are under the MIT License. Its permission notice, which applies to each copyright line below:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## gpu-utils

- Project: https://github.com/AnandChowdhary/gpu-utils
- Author: Anand Chowdhary
- Licence: MIT, Copyright (c) 2026 Anand Chowdhary
- Into: `src/runtime/program.ts`
- Taken from `packages/runtime/src/program.ts`: compiling each pass into a compute pipeline inside a validation error scope, uploading buffers padded to a multiple of 16 bytes (at least 16), encoding every dispatch into one compute pass of one command encoder, and reading the result back through a `MAP_READ` staging buffer.
- Taken from `packages/runtime/src/gpu.ts`: the buffer usage flags inlined as numbers, so the module touches no WebGPU global at import time.
- Changed here: one explicit bind group layout for the fixed bindings instead of `auto` layouts, and ping-pong activation buffers between ops.

## gpu-icons-search

- Project: https://github.com/antfu/gpu-icons-search
- Author: Anthony Fu
- Licence: MIT, Copyright (c) 2025-PRESENT Anthony Fu <https://github.com/antfu>
- Into: `test/helpers/gpu-rig.ts`, `src/harness/parity.ts`, `src/runtime/webgpu.ts`
- Taken from `training/src/gpu.ts`: opening a Dawn device in Node with `create([])` from the `webgpu` package while keeping that instance referenced, so garbage collection cannot crash the process (`gpu-rig.ts` keeps it at module level, `parity.ts` one per `webgpu` package, and `webgpu.ts` asks the caller to keep it), and naming the adapter by joining its vendor, architecture and description.
