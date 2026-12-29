import type { DocsRenderFunction } from '@vite-hub/docs/runnable'
import run from '../../../playground/render.ts'

// The sandboxed output document cannot inherit the site's palette or typography.
const style = `<style>
:root {
  color-scheme: light;
  --muted: light-dark(#67625c, #b1aa9d);
  --accent: light-dark(#b24b0a, #f2711c);
  --rule: light-dark(#e5e3de, #393733);
  --mono: ui-monospace, monospace;
}
@media (prefers-color-scheme: dark) { :root { color-scheme: dark } }
body {
  background: light-dark(#fdfcf9, #0f0f0e);
  color: light-dark(#181613, #f6f5f0);
  padding: clamp(.75rem, 4vw, 1.5rem);
  font: .9375rem/1.5 system-ui, sans-serif;
  overflow-wrap: anywhere;
}
section + section { margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--rule) }
p, h2, ol { margin: 0 }
h2 { display: flex; align-items: baseline; gap: .75rem; margin-bottom: .5rem; font: inherit; font-weight: 600 }
h2 span, data { color: var(--muted); font: .8125rem/1.5 var(--mono); white-space: nowrap }
h2 q + span { margin-left: auto }
[data-tags] { display: flex; flex-wrap: wrap; align-items: end; gap: .625rem 1rem }
ruby { display: flex; flex-direction: column-reverse; align-items: center; max-width: 100%; font-size: 1rem }
[data-untagged] { color: var(--muted); font-size: 1rem }
rt { font: 600 .8125rem/1.4 var(--mono); color: var(--accent) }
ruby[data-tag=other] rt { font-weight: 400; color: var(--muted) }
[data-ranking] { padding: 0; counter-reset: rank }
[data-ranking] li {
  display: grid;
  grid-template-columns: 1.25rem minmax(0, 1fr) minmax(0, 1.6fr) auto;
  gap: 0 .5rem;
  align-items: baseline;
  padding: .2rem 0;
}
[data-ranking] data { grid-column: -2 / -1 }
[data-ranking] li::before { counter-increment: rank; content: counter(rank) / ""; color: var(--muted) }
code { font: .875rem/1.5 var(--mono) }
[data-ranking] li > span { color: var(--muted); font-size: .875rem }
[data-ranking] li:first-child :is(code, data) { color: var(--accent); font-weight: 600 }
data { text-align: right; font-variant-numeric: tabular-nums }
[data-limit], [data-problem], [data-needs-training] { border-left: 2px solid var(--accent); padding-left: .75rem; margin-bottom: .75rem }
@media (max-width: 32rem) {
  [data-ranking] li { grid-template-columns: 1rem minmax(0, 1fr) auto }
  [data-ranking] li > span { grid-area: 2 / 2 / auto / -1 }
}
@media (width > 18rem) {
  [data-score] { position: absolute; clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden }
}
@media (max-width: 18rem) {
  h2 { flex-wrap: wrap; gap: .25rem }
  q { flex-basis: 100% }
  [data-ranking] li { grid-template-columns: 1rem minmax(0, 1fr) }
  [data-ranking] data { text-align: left }

  h2 span:not(:first-child) { display: none }
}
</style>`

/** The render module of /playground. The trained `weights.bin` of the example comes as a binary asset. */
const render: DocsRenderFunction = async (files, { example }) => {
  const result = await run({ ...files, ...example.assets })
  return { html: result.html ? style + result.html : '', issues: result.issues ?? [] }
}

export default render
