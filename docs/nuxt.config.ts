const status =
  'gpu-engine is pre-release and not published on npm yet (package.json is marked private: true; install from a local tarball). Milestones M0 through M6 are done and required in CI (pnpm milestones --require M1,M2,M3,M4,M5,M6). Working today: defineModel, defineEval, defineDataset, features, layers, int6, sealed, tokenize, GpuEngineError, loadModel and availability on CPU and WebGPU; all four layers (embed, conv, biScan, dense) and all three heads (tag, pooled, retrieve) on CPU and WGSL; plan, forward, train with Adam, warm-up and cosine decay, int6 quantization-aware training, seeds, time budget and retrieve negatives; weights format v1, diagnostic helpers, loadProject, renderModelCard, renderResults, sealed test-set enforcement levels 1 to 3 (including promote --seal), ship checks, gpu-engine new with tag, pooled and retrieve starters, the shipped skill (skills/gpu-engine/SKILL.md) and package llms.txt, all six CLI commands (new, loop with --fail and --mark, promote with --verify and --seal, parity, inspect, doctor), and promoted examples (examples/tag, examples/pooled, examples/retrieve) with parity on a software adapter. Every WebGPU test, parity run and the five-sweep auto threshold (AUTO_WEBGPU_MIN_MACS = 51314688) ran on Mesa llvmpipe through Dawn (the webgpu package) in Node only; real GPUs and real browsers have not been run. Planned for a later version (SPEC section 6, no milestone assigned): written or teacher data with provenance, blind second labels, warm start and distillation, and budget-bounded sweeps. Full status: https://gpu-engine.dev/docs/start/status'

// A WebContainer needs SharedArrayBuffer, so only the page that boots one is cross-origin isolated.
const isolated = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
}

export default defineNuxtConfig({
  modules: ['vite-hub/nuxt', '@vite-hub/docs/nuxt'],
  docs: {
    site: {
      name: 'gpu-engine',
      url: 'https://gpu-engine.dev',
      description:
        'Define tiny models in TypeScript, train int6 weights and gate releases on a sealed test set. Run them on WebGPU or CPU with zero runtime dependencies.',
      logo: { light: '/logo.svg', dark: '/logo-dark.svg' },
      badge: {
        label: 'pre-release',
        tooltip:
          'Not on npm yet; all v1 commands and heads (tag, pooled, retrieve) work, and WebGPU parity ran on a software adapter (llvmpipe) only.',
      },
    },
    start: {
      section: 'start',
      links: [{ label: 'Model playground', to: '/playground', icon: 'i-lucide-flask-conical' }],
    },
    banner: 'Pre-release: M0 to M6 pass in CI; not on npm yet, and WebGPU ran on a software adapter (llvmpipe) only.',
    // The playground is an app page outside the content folder.
    sitemap: ['/playground'],
    // The playground renders on request with its isolation headers, so the checker has no page to read there.
    linkChecker: { excludeLinks: ['/playground'] },
    llms: { details: status },
    mcp: { name: 'gpu-engine' },
    github: false,
    assistant: false,
    comments: false,
    ogImage: { component: 'Docs' },
  },
  css: ['~/assets/css/main.css'],
  app: {
    head: {
      link: [
        { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' },
        { rel: 'apple-touch-icon', href: '/logo-512.png' },
      ],
    },
  },
  routeRules: {
    '/playground': { headers: isolated },
  },
  // The ViteHub Console at console.vitehub.dev, with the CMS of server/content.ts in its Content section. Its calls are
  // signed with the key in the Worker's VITEHUB_CONSOLE_KEY_CONSOLE_<id> secret, which the Console shows when the app is
  // linked. Visitors get the prerendered pages.
  vitehub: {
    name: 'gpu-engine-docs',
    host: 'cloudflare',
    // Signed Console calls name this origin, never the Host of a request.
    publicUrl: 'https://gpu-engine.dev',
    console: true,
    // The CMS editor sessions. .github/workflows/docs.yml applies server/databases/default/migrations before each
    // deploy.
    database: {
      driver: 'cloudflare',
      databaseId: '94cc6f1b-88ab-49d0-92d9-a45da5e541bf',
      databaseName: 'gpu-engine-docs',
    },
    // The CMS keeps the pages in the repository, so it needs no Blob store.
    blob: false,
  },
  nitro: {
    preset: 'cloudflare_module',
    // The build merges wrangler.jsonc into .output/server/wrangler.json, which the deploy workflow deploys.
    cloudflare: { deployConfig: true, nodeCompat: true },
    // The playground renders on request, so the Worker sends its isolation headers. A prerendered file would not get them.
    prerender: { failOnError: true, ignore: ['/playground'] },
  },
  compatibilityDate: '2026-11-01',
})
