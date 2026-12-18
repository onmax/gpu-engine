# month-range

A tiny model built with gpu-engine. [SPEC.md](./SPEC.md) is the source of truth for what this model does, its data, its baseline and how it is judged. Read it before changing anything. A change to what the model does lands in SPEC.md first.

The library's docs are in `node_modules/gpu-engine/docs/`: the layers and starting layouts in `layers.md`, the commands in `cli.md` and the diagnostic codes in `diagnostics.md`.

## Rules

- Tune on dev.
- Read scores from the promoted report, never from memory.
- Make one change per try.
- Log every try, kept or dropped.
- Never open the test set.

What they mean here:

- `npx gpu-engine loop --log "<the one change>"` trains, scores dev and appends the try to `tries.jsonl`. Once its dev score is in, mark it with `npx gpu-engine loop --mark kept` or `--mark dropped`. Never edit `tries.jsonl` by hand.
- Dev scores come from `loop`. Test scores exist only in `report.json`, `MODEL_CARD.md` and `RESULTS.md`, written by `npx gpu-engine promote`, the one command that reads the test set. Quote them from those files.
- Code never names the test folder. The only allowed mention is the `sealed(...)` call in the eval file; `doctor` and `loop` fail on any other.
- Data comes from the generators in the eval file. After editing a train or dev generator, `loop` stops with `DATA_GENERATOR_CHANGED`; run `npx gpu-engine loop --regenerate train` (or `dev`, or `train,dev`) to rewrite those files and their lock entries, and commit them with the change. The test set is never regenerated.
- After a promotion, a changed model file is expected while tuning: `inspect` runs the new candidate, and `promote --verify` fails with `WEIGHTS_DEFINITION_MISMATCH` until you promote once, when dev says the model is done.
- `npx gpu-engine doctor` runs every static check and prints each finding with its code, why and fix.
- `npx gpu-engine parity` compares the CPU and WebGPU outputs. It needs a WebGPU adapter; in Node that is the `webgpu` package.

## Ship

This package is private. It ships inside the gpu-engine npm package as `gpu-engine/month-range`: the root `pnpm build` bundles `src/index.ts` into `dist/month-range.mjs`. `npx gpu-engine promote` writes the weights, and `npm run build` (`gpu-engine build`) writes this folder's own `dist/`, which the gate checks. `npm run typecheck` checks the package, and `test/models/month-range.test.ts` at the repository root checks the ranges. CI runs `doctor` and `promote --verify`.
