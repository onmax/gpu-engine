<script setup lang="ts">
import type { Part } from './examples'

// One line of copy whose backticked spans render as code.
defineProps<{ parts: Part[] }>()
</script>

<template>
  <template v-for="(part, index) in parts" :key="index"
    ><code v-if="part.code">{{ part.text }}</code
    ><template v-else>{{ part.text }}</template></template
  >
</template>
