import { chromium } from 'playwright-core'
import { expect, test } from 'vitest'

// The playground on a phone, in a real browser. It needs a running site and a Chromium that playwright-core can
// launch, so it runs only when PLAYGROUND_URL names the site: `pnpm dev`, then
// `PLAYGROUND_URL=http://localhost:3000 pnpm test test/playground-mobile.test.ts`.
const site = process.env.PLAYGROUND_URL

test.skipIf(!site)('at 390px wide, every playground control stays on screen', { timeout: 60_000 }, async () => {
  const browser = await chromium.launch()
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } })
    await page.goto(new URL('/playground?example=command-search', site).href)
    await page.locator('.vh-workspace button').first().waitFor()
    const offScreen = await page.evaluate(() =>
      [...document.querySelectorAll<HTMLElement>('main :is(button, a, [role=tab])')]
        .filter((control) => control.checkVisibility({ visibilityProperty: true }))
        .map((control) => ({
          label: control.innerText.trim() || control.ariaLabel,
          box: control.getBoundingClientRect(),
        }))
        .filter(({ box }) => box.left < 0 || box.right > window.innerWidth)
        .map(({ label }) => label),
    )
    expect(offScreen).toEqual([])
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  } finally {
    await browser.close()
  }
})
