<script setup lang="ts">
import { BrowserSupportNotice, usePlaygroundDevice } from '@vite-hub/ui/workspace'
import { examples } from './examples'
import Inline from './Inline.vue'
import Notes from './Notes.vue'
import Workspace from './Workspace.vue'

// Tablets and desktops that can run a WebContainer get the workspace. Phones, other browsers and the server render
// get the intro, which scrolls like any page.
const { device, supported } = usePlaygroundDevice()
const state = computed(() => {
  if (device.value === 'pending' || supported.value === undefined) return 'pending'
  if (device.value === 'phone') return 'phone'
  return supported.value ? 'workspace' : 'unsupported'
})
</script>

<template>
  <div class="pg-page" :class="{ 'has-workspace': state === 'workspace' }" :data-state="state">
    <ClientOnly v-if="state === 'workspace'">
      <Workspace />
    </ClientOnly>

    <article v-else class="pg-intro">
      <h1>Model playground</h1>
      <p class="pg-lead">
        Choose an example and edit its <code>.model.ts</code>, <code>.eval.ts</code> or <code>decode.ts</code> file. The
        preview typechecks your edits against gpu-engine's type declarations and reports any TypeScript errors.
      </p>

      <p v-if="state === 'phone'" class="pg-device">
        Use a tablet or desktop to open the editor and typecheck the examples.
      </p>
      <BrowserSupportNotice
        v-if="state === 'unsupported'"
        :supported="false"
        description="Use Chrome, Edge or Firefox on a desktop to run the editor and typecheck the examples."
      />

      <ul class="pg-examples" aria-label="Example model">
        <li v-for="example in examples" :key="example.name">
          <h2>
            <code>{{ example.name }}</code>
          </h2>
          <p><Inline :parts="example.about" /></p>
          <p><strong>Try:</strong> <Inline :parts="example.prompt" /></p>
        </li>
      </ul>

      <Notes />
    </article>
  </div>
</template>

<style scoped>
/* The workspace fills the page under the header, so the page itself never scrolls. The intro is an ordinary page. */
.pg-page {
  display: flex;
  min-height: calc(100dvh - var(--ui-header-height));
  flex-direction: column;
}

.pg-page.has-workspace {
  height: calc(100dvh - var(--ui-header-height));
}

/* Until the device is known, a desktop shows an empty frame instead of an intro that the workspace then replaces. */
@media (min-width: 48rem) {
  .pg-page[data-state='pending'] .pg-intro {
    visibility: hidden;
  }
}

.pg-intro {
  display: flex;
  width: 100%;
  max-width: 44rem;
  flex-direction: column;
  gap: 1.5rem;
  margin-inline: auto;
  padding: 2rem 1rem 4rem;
}

.pg-intro h1 {
  margin: 0;
  color: var(--ui-text-highlighted);
  font-size: 2rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  line-height: 1.1;
}

.pg-lead {
  margin: -0.5rem 0 0;
  color: var(--ui-text-muted);
  font-size: 1rem;
  line-height: 1.6;
}

.pg-device {
  margin: 0;
  padding: 0.75rem 1rem;
  border: 1px solid var(--ui-border);
  border-radius: calc(var(--ui-radius) * 1.5);
  background: var(--ui-bg-muted);
  color: var(--ui-text);
  font-size: 0.875rem;
}

.pg-examples {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 0;
  border-top: 1px solid var(--ui-border);
  list-style: none;
}

.pg-examples li {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
  padding: 1rem 0;
  border-bottom: 1px solid var(--ui-border);
  color: var(--ui-text-muted);
  font-size: 0.875rem;
  line-height: 1.6;
}

.pg-examples h2 {
  margin: 0;
  color: var(--ui-text-highlighted);
  font-size: 0.875rem;
  font-weight: 600;
}

.pg-examples p {
  margin: 0;
}

.pg-examples strong {
  color: var(--ui-text-highlighted);
  font-weight: 600;
}

.pg-intro code {
  color: var(--ui-text-toned);
  font-family: var(--font-mono);
  font-size: 0.8125rem;
}

.pg-examples h2 code {
  color: inherit;
  font-size: 0.875rem;
}

@media (min-width: 40rem) {
  .pg-intro {
    padding: 3rem 1.5rem 5rem;
  }

  .pg-intro h1 {
    font-size: 2.25rem;
  }
}
</style>
