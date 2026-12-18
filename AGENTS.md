# gpu-engine

[SPEC.md](./SPEC.md) is the source of truth for behaviour. The API, the layer catalog, the evaluation method and the sealed test set rules are written there first.

## Rules

- A behaviour change starts in SPEC.md, then its test, then the code.
- Vite+ (`vp`) formats, lints, packs and tests from `vite.config.ts`. `pnpm check:fix` formats and applies lint fixes.
- `pnpm exec vp run check:doctor` runs Vite Doctor with every activated pack's strict preset and fails on any warning. Fix its findings in the code. Never suppress them.
- A new diagnostic code goes into `src/errors.ts` with a why and a fix, or into `src/runtime-errors.ts` when code reachable from `src/index.ts` reports it (`src/load-errors.ts` when `loadModel` or `run` does); then run `pnpm docs:diagnostics` to regenerate `docs/diagnostics.md`.
- A change to WGSL or the runtime also runs `pnpm test:gpu`, which fails without a WebGPU adapter (Mesa lavapipe works).
- Before pushing, run `pnpm milestones --require M1,M2,M3,M4,M5,M6` and verify it exits 0.
- CI runs `pnpm leak` with the `GPU_ENGINE_LEAK_PATTERN` secret. Keep the pattern and the names it matches out of the repository.
- CI and the docs deploy run on two self-hosted runners on ServaRICA (label `gpu-engine`) while the repository variable `RUNS_ON` is set to `["self-hosted", "gpu-engine"]`. Delete the variable to move them back to GitHub-hosted runners. The npm publish job always runs on GitHub-hosted runners.
- Use conventional commits.
- Nothing reachable from `src/index.ts` imports an external package or a `node:` module (`test/dependencies.test.ts`). The harness, the trainer and the CLI may use packages in `dependencies`; prefer a Node 24 built-in to a package.
- A layer lands whole: forward pass, backward pass, finite-difference gradient test, CPU implementation and WGSL template, in one change.
- The API is deliberately low-level and written for agents. Do not add presets or defaults that hide the model.
- Never weaken the sealed test set invariants in SPEC.md, in code, tests or docs.
- An example is promoted once per test set. A second attempt needs a fresh test set written by someone who has not seen the model, and the example's SPEC.md reports both attempts.
- `models/<name>` is a model that ships as `gpu-engine/<name>` (SPEC section 12, Models). A new one needs an entry in `vite.config.ts` `pack`, an export in `package.json` and a path in `tsconfig.json`. Follow its own `AGENTS.md` when tuning it.
- A GPU parity or speed result names its adapter. Results from a software adapter say "software adapter (llvmpipe)", "real GPU: not run" and "real browser: not run".
- `docs/` holds the library docs (`docs/*.md`, shipped) and the docs site, a private Nuxt app with its own lockfile (SPEC section 12, Docs site). Run its checks from `docs/`: `pnpm install`, `pnpm test`, `pnpm typecheck` and `pnpm build`. The zero-dependency rule applies to the root package.
- `docs/ecosystem.json` is synced by `pnpm ecosystem` in `docs/` from the private list repository, and the sync needs the same pattern as `pnpm leak`; never edit it by hand. The Ecosystem page is generated from it.
- Site prose in `docs/content/` comes from the writer model. Code agents report a wrong fact on a page rather than rewriting its prose. The Layers and Diagnostics pages are generated from `docs/layers.md` and `docs/diagnostics.md`; change those files, never the generated pages.
- Site pages do not link to github.com, since the repository is private, and do not name the site's tooling. Its code and config may name its tooling packages; `pnpm leak` allows that only in `docs/` files that are not Markdown.
- Check real exit codes. Do not pipe a command into `tail` or `head` and chain the next step on `&&`: the pipe hides the failure.
- Never commit temporary files.
- No em dashes in code, docs or commit messages.
- Do not name downstream users, products or integrations of this library in the repository, issues, commits or docs.
