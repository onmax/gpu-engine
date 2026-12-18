<script setup lang="ts">
// The share image of every page, after the README banner: the dark banner ground, the site name as a mono wordmark,
// the page title and description, and the logo's cell grid in orange on the right.
withDefaults(
  defineProps<{
    title?: string
    description?: string
    site?: string
    section?: string
    logo?: string
    host?: string
  }>(),
  { title: '', description: '', site: '', section: '', logo: '', host: '' },
)

// The logo's 4 x 4 grid: the opacity of each orange cell, or 0 for an empty cell.
const cells = [
  [1, 0.35, 0.65, 0],
  [0.35, 1, 0, 0.65],
  [0.65, 0, 1, 0.35],
  [0, 0.65, 0.35, 1],
]
</script>

<template>
  <div class="w-full h-full flex" style="background-color: #0f0f0e; color: #f6f5f0; font-family: Geist">
    <div class="flex flex-col justify-between p-[72px]" style="width: 820px">
      <div class="flex items-center gap-4">
        <img v-if="logo" :src="logo" alt="" class="w-12 h-12" />
        <span class="text-[40px] font-bold" style="font-family: 'Geist Mono'; letter-spacing: -0.04em">{{ site }}</span>
        <span v-if="section" class="text-[32px]" style="color: #868073">/</span>
        <span v-if="section" class="text-[32px]" style="color: #b1aa9d">{{ section }}</span>
      </div>

      <div class="flex flex-col gap-6">
        <span
          class="text-[68px] font-semibold"
          style="line-height: 1.05; letter-spacing: -0.035em; text-wrap: balance"
          >{{ title }}</span
        >
        <span
          v-if="description"
          class="text-[30px]"
          style="color: #b1aa9d; line-height: 1.35; line-clamp: 2; text-overflow: ellipsis; overflow: hidden"
          >{{ description }}</span
        >
      </div>

      <span class="text-[24px]" style="color: #868073; font-family: 'Geist Mono'">{{ host }}</span>
    </div>

    <div class="flex flex-1 items-center justify-center">
      <div class="flex flex-col p-[18px] gap-[14px]" style="background-color: #1b1b1a; border-radius: 30px">
        <div v-for="(row, y) in cells" :key="y" class="flex gap-[14px]">
          <div
            v-for="(opacity, x) in row"
            :key="x"
            class="w-[64px] h-[64px]"
            :style="{ borderRadius: '12px', backgroundColor: opacity ? '#F2711C' : '#2a2a2a', opacity: opacity || 1 }"
          />
        </div>
      </div>
    </div>
  </div>
</template>
