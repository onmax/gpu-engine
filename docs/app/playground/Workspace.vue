<script setup lang="ts">
import { Status, type StatusTone } from '@vite-hub/ui'
import {
  WorkspaceBootStatus,
  WorkspaceEditor,
  WorkspaceFileTree,
  WorkspaceShell,
  WorkspaceTerminal,
  type WorkspaceTabItem,
} from '@vite-hub/ui/workspace'
import { useWebContainer } from '@vite-hub/web-container/vue'
import {
  editable,
  examples,
  snapshot,
  stateFile,
  template,
  checkState,
  type CheckState,
  type Example,
  type Files,
} from './examples'
import Inline from './Inline.vue'
import Notes from './Notes.vue'

const first = examples[0]!
const current = shallowRef<Example>(first)

// The container gets the check server and the example files. The snapshot holds typescript and gpu-engine's type
// declarations in node_modules, so nothing installs and no gpu-engine JavaScript reaches the browser.
const workspace = useWebContainer({
  files: { ...template, ...first.files },
  snapshot,
  install: false,
  port: 3000,
})

// Edits survive a switch to another example and back, for as long as the page is open.
const drafts = new Map<string, Files>()

const paths = computed(() => editable(current.value))
const edited = computed(() => paths.value.filter((path) => workspace.files.value[path] !== current.value.files[path]))
const selected = ref(paths.value[0]!)

const source = computed({
  get: () => workspace.files.value[selected.value] ?? '',
  set: (value) => void workspace.setFiles({ [selected.value]: value }).catch(() => {}),
})

function filesOf(example: Example) {
  return { ...template, ...(drafts.get(example.name) ?? example.files) }
}

async function open(example: Example) {
  if (example.name === current.value.name) return
  if (edited.value.length > 0)
    drafts.set(
      current.value.name,
      Object.fromEntries(paths.value.map((path) => [path, workspace.files.value[path] ?? ''])),
    )
  else drafts.delete(current.value.name)
  current.value = example
  selected.value = editable(example)[0]!
  check.value = undefined
  // The check server polls the files, so it checks the new example without a restart.
  await workspace.setFiles(filesOf(example), { mode: 'replace' }).catch(() => {})
}

async function reset() {
  drafts.delete(current.value.name)
  await workspace.setFiles({ ...template, ...current.value.files }, { mode: 'replace' }).catch(() => {})
}

// The check server writes its result to the container's file system. Reading it there keeps the page free of the
// preview iframe, so the Output pane is ordinary page text.
const check = shallowRef<CheckState>()
let timer: ReturnType<typeof setTimeout> | undefined
async function poll() {
  const fs = workspace.fs.value
  if (fs && workspace.status.value === 'ready') {
    try {
      const next = checkState.parse(JSON.parse(await fs.readFile(stateFile, 'utf-8')))
      // A result for the previous example stays on disk until the server checks the new one.
      if (next.files.length === 0 || next.files.includes(`${current.value.name}.model.ts`)) {
        if (next.version !== check.value?.version || next.status !== check.value.status) check.value = next
      }
    } catch {}
  }
  timer = setTimeout(poll, 700)
}
onMounted(poll)
onBeforeUnmount(() => clearTimeout(timer))

const ready = computed(
  () => workspace.status.value === 'ready' && !!workspace.previewUrl.value && !workspace.failure.value,
)

// The run-state line, with the labels of the shared playground container.
const stages = new Map<string, string>([
  ['checking', 'Checking browser'],
  ['booting', 'Starting workspace'],
  ['mounting', 'Loading example files'],
  ['installing', 'Installing TypeScript'],
  ['starting', 'Starting check server'],
])
const runState = computed<{ tone: StatusTone; label: string; busy: boolean }>(() => {
  const failure = workspace.failure.value
  if (failure)
    return {
      tone: 'error',
      busy: false,
      label:
        failure.kind === 'install'
          ? 'TypeScript install failed'
          : failure.kind === 'server'
            ? 'Check server stopped'
            : 'Failed to start',
    }
  if (ready.value) return { tone: 'success', busy: false, label: 'Ready' }
  return { tone: 'warning', busy: true, label: stages.get(workspace.status.value) ?? 'Starting' }
})

const tab = ref('terminal')
const tabs: WorkspaceTabItem[] = [{ value: 'terminal', label: 'Console' }]

const where = (error: CheckState['errors'][number]) =>
  error.file ? `${error.file}${error.line ? `:${error.line}:${error.column}` : ''}` : 'tsconfig.json'
function show(error: CheckState['errors'][number]) {
  if (paths.value.includes(error.file)) selected.value = error.file
}
</script>

<template>
  <div class="pg-ws">
    <header class="pg-toolbar">
      <h1 class="pg-title">Model playground</h1>
      <div class="pg-segments" role="group" aria-label="Example model">
        <button
          v-for="example in examples"
          :key="example.name"
          type="button"
          class="pg-segment"
          :aria-pressed="example.name === current.name"
          @click="open(example)"
        >
          {{ example.name }}
        </button>
      </div>
      <span class="pg-run-state" role="status">
        <Status
          :tone="runState.tone"
          :label="runState.label"
          :pulse="runState.busy"
          :colored="runState.tone === 'error'"
        />
      </span>
      <span class="pg-spacer" />
      <UButton
        color="neutral"
        variant="ghost"
        size="sm"
        icon="i-lucide-rotate-ccw"
        label="Reset"
        :disabled="edited.length === 0"
        @click="reset"
      />
    </header>

    <p class="pg-example">
      <span><Inline :parts="current.about" /></span>
      <span><strong>Try:</strong> <Inline :parts="current.prompt" /></span>
    </p>

    <WorkspaceShell
      v-model:tab="tab"
      class="pg-shell"
      layout="playground"
      :tabs="tabs"
      storage-key="gpu-engine:playground"
      label="Model playground"
    >
      <template #files>
        <section class="pg-pane pg-files" aria-label="Files">
          <div class="pg-pane-header">
            <span class="pg-pane-title">Files</span>
          </div>
          <div class="pg-pane-body pg-tree">
            <WorkspaceFileTree v-model:selected="selected" :paths="paths" :modified="edited" label="Files" />
          </div>
        </section>
      </template>

      <template #editor>
        <section class="pg-pane" aria-label="Editor">
          <div class="pg-pane-header">
            <span class="pg-path">{{ selected }}</span>
          </div>
          <div class="pg-pane-body">
            <WorkspaceEditor v-model="source" :path="selected" />
          </div>
        </section>
      </template>

      <template #terminal>
        <WorkspaceTerminal :output="workspace.logs.value" label="Console" />
      </template>

      <template #preview>
        <section class="pg-pane" aria-label="Typecheck">
          <div class="pg-pane-header">
            <span class="pg-pane-title">Typecheck</span>
          </div>
          <div class="pg-pane-body pg-output">
            <div v-if="!ready" class="pg-boot">
              <p v-if="workspace.failure.value" class="pg-muted">
                The playground failed to start or check this example. Reload the page or switch examples to reset the
                workspace.
              </p>
              <p v-else class="pg-muted">Loading the TypeScript checker and gpu-engine type declarations...</p>
              <WorkspaceBootStatus
                :status="workspace.status.value"
                :steps="workspace.steps.value"
                :failure="workspace.failure.value"
                :online="workspace.online.value"
                @retry="workspace.boot()"
                @retry-install="workspace.install()"
                @restart="workspace.restart()"
                @show-output="tab = 'terminal'"
              />
            </div>

            <div v-else class="pg-check" aria-live="polite">
              <p v-if="!check || check.status === 'checking'" class="pg-muted">Checking types</p>
              <template v-else-if="check.status === 'ok'">
                <h2 class="pg-check-title is-ok">No type errors</h2>
                <p class="pg-muted">
                  Checked
                  <template v-for="(file, index) in check.files" :key="file"
                    ><code>{{ file }}</code
                    >{{ index < check.files.length - 1 ? ', ' : '' }}</template
                  >.
                </p>
              </template>
              <template v-else>
                <h2 class="pg-check-title is-error">
                  {{ check.errors.length }} {{ check.errors.length === 1 ? 'type error' : 'type errors' }}
                </h2>
                <ul class="pg-errors">
                  <li v-for="(error, index) in check.errors" :key="index">
                    <button type="button" class="pg-error" :disabled="!paths.includes(error.file)" @click="show(error)">
                      <span class="pg-error-where"
                        >{{ where(error) }}<span v-if="error.code" class="pg-muted"> TS{{ error.code }}</span></span
                      >
                      <span class="pg-error-message">{{ error.message }}</span>
                    </button>
                  </li>
                </ul>
              </template>
            </div>

            <Notes class="pg-output-notes" />
          </div>
        </section>
      </template>
    </WorkspaceShell>
  </div>
</template>

<style scoped>
.pg-ws {
  display: flex;
  min-height: 0;
  flex: 1 1 0;
  flex-direction: column;
}

.pg-toolbar {
  display: flex;
  flex: none;
  align-items: center;
  gap: 0.75rem;
  height: 3.5rem;
  padding: 0 1rem;
  border-bottom: 1px solid var(--ui-border);
}

.pg-title {
  margin: 0;
  color: var(--ui-text-highlighted);
  font-size: 0.875rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  white-space: nowrap;
}

.pg-segments {
  display: inline-flex;
  padding: 0.1875rem;
  border: 1px solid var(--ui-border);
  border-radius: calc(var(--ui-radius) * 1.5);
  background: var(--ui-bg-muted);
}

.pg-segment {
  height: 1.75rem;
  padding: 0 0.625rem;
  border-radius: var(--ui-radius);
  color: var(--ui-text-muted);
  font-family: var(--font-mono);
  font-size: 0.75rem;
  font-weight: 500;
  transition:
    color 150ms,
    background-color 150ms;
}

.pg-segment:hover {
  color: var(--ui-text-highlighted);
}

.pg-segment[aria-pressed='true'] {
  background: var(--ui-bg);
  box-shadow: 0 0 0 1px var(--ui-border);
  color: var(--ui-text-highlighted);
}

.pg-segment:focus-visible {
  outline: 2px solid var(--ui-primary);
  outline-offset: 1px;
}

.pg-run-state {
  display: inline-flex;
  color: var(--ui-text-muted);
  font-size: 0.8125rem;
  white-space: nowrap;
}

.pg-spacer {
  flex: 1;
}

.pg-example {
  display: flex;
  flex: none;
  flex-wrap: wrap;
  gap: 0.25rem 1.5rem;
  margin: 0;
  padding: 0.5rem 1rem;
  border-bottom: 1px solid var(--ui-border);
  background: var(--ui-bg-muted);
  color: var(--ui-text-muted);
  font-size: 0.8125rem;
  line-height: 1.5;
}

.pg-example strong {
  color: var(--ui-text-highlighted);
  font-weight: 600;
}

.pg-example code,
.pg-check code {
  color: var(--ui-text-toned);
  font-family: var(--font-mono);
  font-size: 0.75rem;
}

/* The page draws the frame: the shell fills it edge to edge. */
.pg-shell {
  min-height: 0;
  flex: 1 1 0;
  border: 0;
  border-radius: 0;
}

.pg-pane {
  display: flex;
  min-width: 0;
  min-height: 0;
  flex: 1;
  flex-direction: column;
}

.pg-pane-header {
  display: flex;
  flex: none;
  align-items: center;
  gap: 0.5rem;
  height: 2.25rem;
  padding: 0 0.75rem;
  border-bottom: 1px solid var(--ui-border);
}

.pg-pane-title {
  color: var(--ui-text-muted);
  font-size: 0.75rem;
  font-weight: 500;
}

.pg-path {
  overflow: hidden;
  color: var(--ui-text);
  font-family: var(--font-mono);
  font-size: 0.75rem;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pg-pane-body {
  position: relative;
  display: flex;
  min-height: 0;
  flex: 1;
  flex-direction: column;
}

.pg-files {
  background: var(--ui-bg-muted);
}

.pg-files :deep(.vh-ws-file-tree) {
  --trees-bg-override: var(--ui-bg-muted);
}

.pg-tree {
  overflow: auto;
  padding: 0.25rem 0;
}

.pg-output {
  gap: 2rem;
  overflow: auto;
  padding: 1rem;
}

.pg-boot {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.pg-muted {
  margin: 0;
  color: var(--ui-text-muted);
  font-size: 0.875rem;
}

.pg-check {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

/* The title keeps the text color, so it reads in both modes. A square in the result's color marks it. */
.pg-check-title {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin: 0;
  color: var(--ui-text-highlighted);
  font-size: 0.9375rem;
  font-weight: 600;
  letter-spacing: -0.01em;
}

.pg-check-title::before {
  width: 0.5rem;
  height: 0.5rem;
  border-radius: 2px;
  content: '';
}

.pg-check-title.is-ok::before {
  background: var(--ui-success);
}

.pg-check-title.is-error::before {
  background: var(--ui-error);
}

.pg-errors {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.pg-error {
  display: flex;
  width: 100%;
  flex-direction: column;
  gap: 0.25rem;
  padding: 0.5rem 0.625rem;
  border: 1px solid var(--ui-border);
  border-radius: var(--ui-radius);
  background: var(--ui-bg);
  font-family: var(--font-mono);
  font-size: 0.75rem;
  line-height: 1.5;
  text-align: left;
  transition: border-color 150ms;
}

.pg-error:enabled:hover {
  border-color: var(--ui-border-accented);
}

.pg-error:focus-visible {
  outline: 2px solid var(--ui-primary);
  outline-offset: 1px;
}

.pg-error-where {
  color: var(--ui-text-highlighted);
  font-weight: 600;
}

.pg-error-where .pg-muted {
  font-size: inherit;
  font-weight: 400;
}

.pg-error-message {
  color: var(--ui-text);
  white-space: pre-wrap;
}

.pg-output-notes {
  padding-top: 1.5rem;
  border-top: 1px solid var(--ui-border);
}

@media (prefers-reduced-motion: reduce) {
  .pg-segment,
  .pg-error {
    transition: none;
  }
}
</style>
