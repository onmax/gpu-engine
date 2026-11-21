# Third-party notices

Code copied or closely adapted from other projects is listed here with its project, author, licence, the file it went into and what was taken. Ideas taken without code are credited in SPEC.md section 13 and need no entry.

## gpu-utils

- Project: https://github.com/AnandChowdhary/gpu-utils
- Author: Anand Chowdhary
- Licence: MIT, Copyright (c) 2026 Anand Chowdhary
- Into: `src/runtime/program.ts`
- Taken from `packages/runtime/src/program.ts`: compiling each pass into a compute pipeline inside a validation error scope, uploading buffers padded to 16 bytes, encoding every dispatch into one compute pass of one command encoder, and reading the result back through a `MAP_READ` staging buffer. Changed here: one explicit bind group layout for the fixed bindings instead of `auto` layouts, ping-pong activation buffers between ops, and usage flags inlined as numbers.

## gpu-icons-search

- Project: https://github.com/antfu/gpu-icons-search
- Author: Anthony Fu
- Licence: MIT, Copyright (c) 2025-PRESENT Anthony Fu
- Into: `test/helpers/gpu-rig.ts`
- Taken from `training/src/gpu.ts`: opening a Dawn device in Node with `create([])` from the `webgpu` package, keeping that instance referenced at module level so garbage collection cannot crash the process, and naming the adapter from its vendor, architecture and description.
