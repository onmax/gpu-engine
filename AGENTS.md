# gpu-engine

[SPEC.md](./SPEC.md) is the source of truth for behaviour. The API, the layer catalog, the evaluation method and the sealed test set rules are written there first.

## Rules

- A behaviour change starts in SPEC.md, then its test, then the code.
- Vite+ (`vp`) formats, lints, packs and tests from `vite.config.ts`. `pnpm check:fix` formats and applies lint fixes.
- `pnpm exec vp run check:doctor` runs Vite Doctor with every activated pack's strict preset and fails on any warning. Fix its findings in the code. Never suppress them.
- A new diagnostic code goes into `src/errors.ts` with a why and a fix, or into `src/runtime-errors.ts` when code reachable from `src/index.ts` reports it; then run `pnpm docs:diagnostics` to regenerate `docs/diagnostics.md`.
- A change to WGSL or the runtime also runs `pnpm test:gpu`, which fails without a WebGPU adapter (Mesa lavapipe works).
- Before a push, `pnpm leak` must pass and `pnpm milestones --require M1,M2,M3,M4,M5,M6` must exit 0.
- `pnpm leak` reads the banned-name pattern from `GPU_ENGINE_LEAK_PATTERN` or `~/.config/gpu-engine/leak-pattern` (the format is at the top of `scripts/leak-pattern.ts`) and fails without one. CI passes it from the `GPU_ENGINE_LEAK_PATTERN` secret. Never write the pattern or the names into the repository; ask the maintainer for the file. `GPU_ENGINE_LEAK_SKIP=1` skips it outside CI, and a push still needs a real pass.
- Use conventional commits.
- Nothing reachable from `src/index.ts` imports an external package or a `node:` module (`test/dependencies.test.ts`). The harness, the trainer and the CLI may use packages in `dependencies`; prefer a Node 24 built-in to a package.
- A layer lands whole: forward pass, backward pass, finite-difference gradient test, CPU implementation and WGSL template, in one change.
- The API is deliberately low-level and written for agents. Do not add presets or defaults that hide the model.
- Never weaken the sealed test set invariants in SPEC.md, in code, tests or docs.
- An example is promoted once per test set. A second attempt needs a fresh test set written by someone who has not seen the model, and the example's SPEC.md reports both attempts.
- A GPU parity or speed result names its adapter. Results from a software adapter say "software adapter (llvmpipe)", "real GPU: not run" and "real browser: not run".
- `docs/` holds the library docs (`docs/*.md`, shipped) and the docs site, a private Nuxt app with its own lockfile (SPEC section 12, Docs site). Run its checks from `docs/`: `pnpm install`, `pnpm test`, `pnpm typecheck` and `pnpm build`. The zero-dependency rule applies to the root package.
- `docs/ecosystem.json` is synced by `pnpm ecosystem` in `docs/` from the private list repository, and the sync needs the same pattern as `pnpm leak`; never edit it by hand. The Ecosystem page is generated from it.
- Site prose in `docs/content/` comes from the writer model. Code agents report a wrong fact on a page rather than rewriting its prose. The Layers and Diagnostics pages are generated from `docs/layers.md` and `docs/diagnostics.md`; change those files, never the generated pages.
- Site pages do not link to github.com, since the repository is private, and do not name the site's tooling. Its code and config may name its tooling packages; `pnpm leak` allows that only in `docs/` files that are not Markdown.
- Check real exit codes. Do not pipe a command into `tail` or `head` and chain the next step on `&&`: the pipe hides the failure.
- Never commit temporary files.
- No em dashes in code, docs or commit messages.
- Do not name downstream users, products or integrations of this library in the repository, issues, commits or docs.
