// /playground loads with cross-origin isolation headers, and a page keeps the headers it loaded with. Every link into
// or out of it, including Markdown links and search results, loads a new document.
const isolated = (path: string) => path === '/playground' || path.startsWith('/playground/')

export default defineNuxtPlugin((nuxtApp) => {
  const router = useRouter()
  let mounted = false
  nuxtApp.hook('app:mounted', () => {
    mounted = true
  })
  router.beforeEach((to, from) => {
    if (!mounted || to.path === from.path || isolated(to.path) === isolated(from.path)) return
    window.location.assign(router.resolve(to).href)
    return false
  })
})
