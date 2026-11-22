<script setup lang="ts">
import Playground from '~/playground/Playground.vue'

definePageMeta({ layout: 'docs', sidebar: 'collapsed' })
useDocsSeo({
  title: 'Model playground',
  description:
    "Edit a gpu-engine model definition in the browser and typecheck its model, eval and decode files against the library's TypeScript declarations.",
})
</script>

<template>
  <Playground />
</template>
