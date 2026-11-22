import cms from 'vite-hub/cms'
import { defineContent } from 'vite-hub/content'
import { docsCollection } from 'vite-hub/docs'

// The emails of the ViteHub Console accounts that may read drafts, edit and publish the pages. The Console signs the
// person who calls, and a Console account takes the verified primary email of the GitHub account it signs in with.
const editors = new Set(['maximogarciamtnez@gmail.com'])

// The Console edits the pages in content/ through the CMS. A save commits to the vitehub/content branch, and a publish
// opens a pull request into main, so a change goes live when it merges and the deploy workflow runs. The CMS reads and
// writes the repository with the Worker's VITEHUB_GITHUB_TOKEN secret.
export default defineContent({
  extends: [cms, { repo: 'onmax/gpu-engine', publish: 'pr' }],
  collections: { docs: docsCollection({ path: 'docs/content/**/*.md' }) },
  // `nuxt dev` has no signed person, so everyone edits there.
  authorize: ({ user }) =>
    import.meta.dev === true || (typeof user?.email === 'string' && editors.has(user.email.toLowerCase())),
})
