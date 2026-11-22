// The brand on top of the docs design: the orange palette from main.css as primary, warm stone neutrals, page titles in
// Geist 600 with tight tracking, the site name in mono like the wordmark, and prose links underlined in the brand color.
export default defineAppConfig({
  ui: {
    colors: {
      primary: 'brand',
      neutral: 'stone',
    },
    header: {
      slots: {
        title: 'shrink-0 font-mono font-semibold text-sm text-highlighted flex items-center gap-2 tracking-[-0.02em]',
      },
    },
    pageHeader: {
      slots: {
        title:
          'min-w-0 flex-[1_1_18rem] text-[2rem] sm:text-[2.25rem] leading-[1.1] tracking-[-0.03em] text-balance font-semibold text-highlighted',
      },
    },
    prose: {
      a: {
        base: 'font-normal underline underline-offset-[0.2em] decoration-(--ui-primary)/50 text-highlighted hover:text-primary hover:decoration-current transition-colors',
      },
    },
  },
})
