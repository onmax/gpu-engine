<script setup lang="ts">
const { site } = useDocsConfig()

// The logo's 4 x 4 grid, as the README banner draws it large: the opacity of each orange cell, or 0 for an empty cell.
const cells = [1, 0.35, 0.65, 0, 0.35, 1, 0, 0.65, 0.65, 0, 1, 0.35, 0, 0.65, 0.35, 1]
</script>

<template>
  <!-- `::product-hero` opens the home page. Its content stays Markdown, so the raw copy for agents keeps every line:
  a status link, the h1, one sentence, and a list of two links that render as the primary and secondary action. -->
  <section class="product-hero not-prose">
    <div class="product-hero-copy">
      <p class="product-hero-brand" aria-hidden="true">
        <img src="/logo.svg" alt="" class="is-light" width="28" height="28" />
        <img src="/logo-dark.svg" alt="" class="is-dark" width="28" height="28" />
        <span>{{ site.name }}</span>
      </p>
      <div class="product-hero-content">
        <slot />
      </div>
    </div>
    <div class="product-hero-mark" aria-hidden="true">
      <span
        v-for="(opacity, index) in cells"
        :key="index"
        class="product-hero-cell"
        :class="{ 'is-empty': !opacity }"
        :style="opacity ? { opacity } : undefined"
      />
    </div>
  </section>
</template>

<style scoped>
.product-hero {
  display: grid;
  gap: 3rem;
  align-items: center;
  width: 100%;
  max-width: var(--vh-content-width);
  margin-inline: auto;
  padding: 3.5rem 1rem 3.5rem;
}

@media (min-width: 40rem) {
  .product-hero {
    padding: 5.5rem 1.5rem 4.5rem;
  }
}

@media (min-width: 64rem) {
  .product-hero {
    grid-template-columns: minmax(0, 1fr) auto;
    max-width: calc(var(--vh-content-width) + 18rem);
  }
}

/* The wordmark, set like the banner: the logo and the name in mono. */
.product-hero-brand {
  display: flex;
  align-items: center;
  gap: 0.625rem;
  margin: 0 0 2rem;
  color: var(--ui-text-highlighted);
  font-family: var(--font-mono);
  font-size: 1.125rem;
  font-weight: 700;
  letter-spacing: -0.04em;
}

.product-hero-brand img {
  width: 1.75rem;
  height: 1.75rem;
}

.product-hero-brand .is-dark,
:global(.dark .product-hero-brand .is-light) {
  display: none;
}

:global(.dark .product-hero-brand .is-dark) {
  display: block;
}

/* The status link, with the orange cell of the logo as its marker. */
.product-hero-content :deep(> p:first-child) {
  margin: 0;
}

.product-hero-content :deep(> p:first-child a) {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  min-height: 1.75rem;
  padding: 0.25rem 0.625rem;
  border: 1px solid var(--ui-border);
  border-radius: calc(var(--ui-radius) * 1.5);
  background: var(--ui-bg);
  color: var(--ui-text-muted);
  font-size: 0.8125rem;
  line-height: 1.25;
  text-decoration: none;
  transition:
    color 150ms,
    border-color 150ms;
}

.product-hero-content :deep(> p:first-child a)::before {
  flex: none;
  width: 0.5rem;
  height: 0.5rem;
  border-radius: 2px;
  background: var(--gpu-orange);
  content: '';
}

.product-hero-content :deep(> p:first-child a:hover) {
  border-color: var(--ui-border-accented);
  color: var(--ui-text-highlighted);
}

.product-hero-content :deep(> h1) {
  margin: 1.5rem 0 0;
  color: var(--ui-text-highlighted);
  font-size: 2.5rem;
  font-weight: 600;
  letter-spacing: -0.035em;
  line-height: 1.05;
  text-wrap: balance;
}

@media (min-width: 40rem) {
  .product-hero-content :deep(> h1) {
    font-size: 3.5rem;
  }
}

.product-hero-content :deep(> h1 + p) {
  max-width: 38rem;
  margin: 1.25rem 0 0;
  color: var(--ui-text-muted);
  font-size: 1.125rem;
  line-height: 1.75rem;
  text-wrap: pretty;
}

/* The two actions: the first is the filled primary button. */
.product-hero-content :deep(> ul) {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin: 2rem 0 0;
  padding: 0;
  list-style: none;
}

.product-hero-content :deep(> ul li) {
  margin: 0;
  padding: 0;
}

.product-hero-content :deep(> ul a) {
  display: inline-flex;
  align-items: center;
  height: 2.5rem;
  padding-inline: 1rem;
  border: 1px solid var(--ui-border-accented);
  border-radius: calc(var(--ui-radius) * 1.5);
  color: var(--ui-text-highlighted);
  font-size: 0.9375rem;
  font-weight: 500;
  text-decoration: none;
  transition:
    background-color 150ms,
    border-color 150ms;
}

.product-hero-content :deep(> ul a:hover) {
  background-color: var(--ui-bg-elevated);
}

.product-hero-content :deep(> ul li:first-child a) {
  border-color: var(--ui-primary);
  background-color: var(--ui-primary);
  color: var(--primary-foreground);
}

.product-hero-content :deep(> ul li:first-child a:hover) {
  border-color: var(--color-brand-800);
  background-color: var(--color-brand-800);
}

:global(.dark .product-hero-content > ul li:first-child a:hover) {
  border-color: var(--color-brand-400);
  background-color: var(--color-brand-400);
}

/* The logo at banner scale: the dark tile in both modes, so the orange cells read the same way. */
.product-hero-mark {
  display: none;
}

@media (min-width: 64rem) {
  .product-hero-mark {
    display: grid;
    grid-template-columns: repeat(4, 3.5rem);
    gap: 0.75rem;
    padding: 1rem;
    border-radius: 3rem;
    background: var(--gpu-tile);
  }
}

:global(.dark .product-hero-mark) {
  box-shadow: 0 0 0 1px var(--ui-border);
  background: #1b1b1a;
}

.product-hero-cell {
  width: 3.5rem;
  height: 3.5rem;
  border-radius: 0.625rem;
  background: var(--gpu-orange);
}

.product-hero-cell.is-empty {
  background: var(--gpu-empty);
}
</style>
