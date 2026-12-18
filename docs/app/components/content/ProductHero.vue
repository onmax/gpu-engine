<script setup lang="ts">
import { isCopyTarget } from '#shared/copy-clicks'

const { site } = useDocsConfig()
const slots = useSlots()

// The two ways in: a prompt to paste into a coding agent, and the command a person runs.
const tabs = [
  { slot: 'agents', label: 'For agents' },
  { slot: 'humans', label: 'For humans' },
].filter((tab) => slots[tab.slot])
const tab = ref(tabs[0]?.slot)

const tabIds = useId()
const tabButtons = ref<HTMLButtonElement[]>([])

// Arrow keys, Home and End move between tabs, as the ARIA tabs pattern does.
function onTabKey(event: KeyboardEvent, index: number) {
  const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key]
  if (next === undefined) return
  event.preventDefault()
  const target = (next + tabs.length) % tabs.length
  tab.value = tabs[target]!.slot
  tabButtons.value[target]?.focus()
}

// A snippet longer than two lines shows its first two until the reader opens it. The copy button still copies all of it.
const CLAMP_LINES = 2
const expanded = ref(false)
const clamped = ref<Record<string, boolean>>({})
const panels = new Map<string, HTMLElement>()
let resizes: ResizeObserver | undefined

// A template ref callback gets the element, or null on unmount. Templates cannot read `HTMLElement`, so the check is here.
function setPanel(slot: string, el: unknown) {
  if (el instanceof HTMLElement) panels.set(slot, el)
}

function measure(slot: string) {
  const code = panels.get(slot)?.querySelector('pre code')
  if (!code) return
  const lineHeight = Number.parseFloat(getComputedStyle(code).lineHeight)
  clamped.value[slot] = code.scrollHeight > lineHeight * CLAMP_LINES + 1
}

onMounted(() => {
  resizes = new ResizeObserver(() => tabs.forEach((item) => measure(item.slot)))
  for (const panel of panels.values()) resizes.observe(panel)
})

onBeforeUnmount(() => resizes?.disconnect())

// A copy is the home page's conversion, so each click on a tab's copy button (the code frame's "Copy code" button)
// sends a beacon that names only the tab. A failed send changes nothing on the page (SPEC section 12, Docs site).
function countCopy(event: MouseEvent, slot: string) {
  if (!isCopyTarget(slot) || !(event.target instanceof Element)) return
  if (!event.target.closest('button[aria-label="Copy code"]')) return
  navigator.sendBeacon?.(`/api/copy/${slot}`)
}

// The logo's 4 x 4 grid, as the README banner draws it large: the opacity of each orange cell, or 0 for an empty cell.
const cells = [1, 0.35, 0.65, 0, 0.35, 1, 0, 0.65, 0.65, 0, 1, 0.35, 0, 0.65, 0.35, 1]
</script>

<template>
  <!-- `::product-hero` opens the home page. Its content stays Markdown, so the raw copy for agents keeps every line:
  the h1 and one sentence, a prompt for agents and a command for people in the `#agents` and `#humans` slots, and in
  `#links` a list of two links that render as the primary and secondary action. -->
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
      <div v-if="tabs.length" class="product-hero-tabs">
        <div role="tablist" aria-label="Start with gpu-engine" class="product-hero-tablist">
          <button
            v-for="(item, index) in tabs"
            :id="`${tabIds}-tab-${item.slot}`"
            :key="item.slot"
            ref="tabButtons"
            type="button"
            role="tab"
            class="product-hero-tab"
            :aria-selected="tab === item.slot"
            :aria-controls="`${tabIds}-panel-${item.slot}`"
            :tabindex="tab === item.slot ? 0 : -1"
            @click="tab = item.slot"
            @keydown="onTabKey($event, index)"
          >
            {{ item.label }}
          </button>
        </div>
        <div
          v-for="item in tabs"
          v-show="tab === item.slot"
          :id="`${tabIds}-panel-${item.slot}`"
          :key="item.slot"
          :ref="(el) => setPanel(item.slot, el)"
          role="tabpanel"
          class="product-hero-panel docs-content"
          :class="{ 'is-clamped': clamped[item.slot] && !expanded }"
          :aria-labelledby="`${tabIds}-tab-${item.slot}`"
          @click="countCopy($event, item.slot)"
        >
          <slot :name="item.slot" />
          <button
            v-if="clamped[item.slot]"
            type="button"
            class="product-hero-more"
            :aria-expanded="expanded"
            :aria-controls="`${tabIds}-panel-${item.slot}`"
            @click="expanded = !expanded"
          >
            {{ expanded ? 'Show less' : 'Read more' }}
          </button>
        </div>
      </div>
      <div v-if="slots.links" class="product-hero-links">
        <slot name="links" />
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

.product-hero-content :deep(> h1) {
  margin: 0;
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

/* The audience switch and its snippet share one frame, drawn like the docs' code frames: the switch is the frame's
   header, and the code block inside drops its own frame. The radii are concentric: the frame is 0.75rem, the switch
   sits 0.375rem in, so each tab is 0.375rem. */
.product-hero-tabs {
  max-width: 38rem;
  margin-top: 1.75rem;
  overflow: hidden;
  border: 1px solid var(--ui-border);
  border-radius: 0.75rem;
  background: var(--ui-bg-muted);
}

.product-hero-tablist {
  display: flex;
  gap: 0.125rem;
  padding: 0.375rem;
  border-bottom: 1px solid var(--ui-border);
}

.product-hero-tab {
  padding: 0.3125rem 0.75rem;
  border-radius: 0.375rem;
  color: var(--ui-text-muted);
  font-size: 0.8125rem;
  font-weight: 500;
  cursor: pointer;
  transition:
    color 150ms,
    background-color 150ms,
    box-shadow 150ms;
}

@media (hover: hover) {
  .product-hero-tab:hover {
    color: var(--ui-text-highlighted);
  }
}

.product-hero-tab[aria-selected='true'] {
  background: var(--ui-bg);
  color: var(--ui-text-highlighted);
  box-shadow: inset 0 0 0 1px var(--ui-border-accented);
}

.product-hero-tab:focus-visible {
  outline: 2px solid var(--ui-primary);
  outline-offset: 1px;
}

/* Inside this frame the switch's border is the only line above the code. */
.product-hero-panel > :deep(*) {
  margin-block: 0;
}

.product-hero-panel :deep(:is(.ck, .ct)) {
  border: 0;
  border-radius: 0;
  background: transparent;
  box-shadow: none;
}

.product-hero-panel :deep(:is(.ck, .ct))::before {
  display: none;
}

/* The snippet's language label says nothing here, so its bar leaves the code and its copy button sits at the right
   end of the audience switch, in the frame's header. The code then needs no room for the bar above it. The `:is()`
   gives this rule the weight of comark-ui's terminal frame rule, which pads shell blocks for its bar. */
.product-hero-tabs {
  position: relative;
}

.product-hero-panel :deep(.ck-title) {
  display: none;
}

.product-hero-panel > :deep(div.ck) {
  position: static;
}

.product-hero-panel > :deep(div.ck[data-comark-frame]:is(*, [data-code-frame]) > pre) {
  padding-block: 1rem;
}

.product-hero-panel > :deep(div.ck) > .ck-bar {
  --_comark-border: transparent;
  top: 0;
  right: 0;
  left: auto;
  height: calc(2 * 0.375rem + 1.8125rem);
  padding: 0 0.375rem;
  background: transparent;
}

/* The agent prompt is prose for copying, so it wraps instead of scrolling out of the box. */
.product-hero-panel :deep(pre) {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

/* A block, so the script can measure its lines. */
.product-hero-panel :deep(pre code) {
  display: block;
}

/* Closed, the snippet keeps two lines and fades the second, so it reads as cut. */
.product-hero-panel.is-clamped :deep(pre code) {
  max-height: 2lh;
  overflow: hidden;
  mask-image: linear-gradient(to bottom, #000 1lh, rgb(0 0 0 / 0.35) 2lh);
}

.product-hero-panel:has(.product-hero-more) > :deep(div.ck[data-comark-frame]:is(*, [data-code-frame]) > pre) {
  padding-bottom: 0.5rem;
}

.product-hero-more {
  margin: 0 0 0.875rem 1rem;
  color: var(--ui-text-muted);
  font-size: 0.8125rem;
  font-weight: 500;
  cursor: pointer;
  transition: color 150ms;
}

@media (hover: hover) {
  .product-hero-more:hover {
    color: var(--ui-text-highlighted);
  }
}

.product-hero-more:focus-visible {
  border-radius: 0.25rem;
  outline: 2px solid var(--ui-primary);
  outline-offset: 2px;
}

/* The two actions: the first is the filled primary button. */
.product-hero-links :deep(ul) {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin: 1.75rem 0 0;
  padding: 0;
  list-style: none;
}

.product-hero-links :deep(ul li) {
  margin: 0;
  padding: 0;
}

.product-hero-links :deep(ul a) {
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

.product-hero-links :deep(ul a:hover) {
  background-color: var(--ui-bg-elevated);
}

.product-hero-links :deep(ul li:first-child a) {
  border-color: var(--ui-primary);
  background-color: var(--ui-primary);
  color: var(--primary-foreground);
}

.product-hero-links :deep(ul li:first-child a:hover) {
  border-color: var(--color-brand-800);
  background-color: var(--color-brand-800);
}

:global(.dark .product-hero-links ul li:first-child a:hover) {
  border-color: var(--color-brand-400);
  background-color: var(--color-brand-400);
}

/* The logo at banner scale: the dark tile in both modes, so the orange cells read the same way. The corners are
   concentric: the tile's radius is the cells' radius plus the padding around them. */
.product-hero-mark {
  display: none;
}

@media (min-width: 64rem) {
  .product-hero-mark {
    display: grid;
    grid-template-columns: repeat(4, 3.5rem);
    align-self: start;
    gap: 0.875rem;
    margin-top: 4rem;
    padding: 1.5rem;
    border-radius: calc(0.75rem + 1.5rem);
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
  border-radius: 0.75rem;
  background: var(--gpu-orange);
}

.product-hero-cell.is-empty {
  background: var(--gpu-empty);
}
</style>
