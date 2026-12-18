import type { DocsRenderFunction } from '@vite-hub/docs/runnable'
import run from '../../../playground/render.ts'

// The output frame is a plain page. These rules lay out the tags and the rankings that gpu-engine's render writes.
const style = `<style>
section{margin:0 0 1.25rem}q{font-weight:600}p{margin:.25rem 0}
ruby{margin-inline-end:.375rem}rt{font:600 .6875rem/1 ui-monospace,monospace;color:#2563eb}ruby[data-tag=other] rt{color:#9ca3af}
ol{margin:.25rem 0;padding-inline-start:1.25rem}data{color:#6b7280;font:.8125rem ui-monospace,monospace}
[data-needs-training]{padding:.75rem;border:1px solid #f59e0b;border-radius:.375rem}
</style>`

/** The render module of /playground. The trained `weights.bin` of the example comes as a binary asset. */
const render: DocsRenderFunction = async (files, { example }) => {
  const result = await run({ ...files, ...example.assets })
  return { html: result.html ? style + result.html : '', issues: result.issues ?? [] }
}

export default render
