// Train and dev rows for the recipe model: lines built from templates, with one tag per token. `pnpm examples` calls
// `rows` with a seeded random source for each split and trains with `options`.
import { tokenize } from 'gpu-engine'
import type { Example, Random, TrainOptions } from 'gpu-engine'

export const title = 'Recipe quantities'

export const options: TrainOptions = {
  seeds: [1],
  epochs: 12,
  batch: 16,
  learningRate: 0.02,
  warmup: 0.1,
  budgetSeconds: 120,
}

const units = ['g', 'kg', 'grams', 'ml', 'l', 'liters', 'cup', 'cups', 'tbsp', 'tsp', 'oz', 'ounces', 'lb', 'pounds']
const pieces = ['pinch', 'slices', 'cloves', 'cans', 'handful']
const times = ['minutes', 'min', 'hours', 'seconds']
const items = [
  'flour',
  'sugar',
  'brown sugar',
  'milk',
  'water',
  'rice',
  'butter',
  'salt',
  'olive oil',
  'oats',
  'black beans',
  'honey',
  'yogurt',
  'pasta',
  'garlic',
  'onions',
  'tomatoes',
  'cheese',
  'cocoa',
  'lemon juice',
  'chicken stock',
  'bread',
]
const words = ['one', 'two', 'three', 'four', 'half', 'ten', 'twelve']
const syllables = ['ba', 'ko', 'mi', 'tu', 're', 'sa', 'lo', 'pe', 'ni', 'vu', 'da', 'ge']

/** A template part: an amount (`A`), a unit (`U`), a piece word (`P`), a time unit (`T`), an item (`I`), or words. */
type Part = 'A' | 'U' | 'P' | 'T' | 'I' | readonly string[]

const templates: readonly (readonly Part[])[] = [
  [['add'], 'A', 'U', ['of'], 'I'],
  [['mix'], 'A', 'U', 'I', ['with'], 'A', 'U', 'I'],
  ['I', [','], 'A', 'U'],
  [['pour'], 'A', 'U', 'I', ['into', 'the', 'bowl']],
  [['bake', 'for'], 'A', 'T', ['at'], 'A', ['degrees']],
  [['we', 'need'], 'A', 'U', ['of'], 'I', ['for', 'the', 'cake']],
  [['buy'], 'A', 'I', ['and'], 'A', 'U', 'I'],
  [['stir', 'in'], 'A', 'U', 'I', ['.']],
  [['let', 'it', 'rest', 'for'], 'A', 'T'],
  [['heat'], 'A', 'U', ['of'], 'I', ['for'], 'A', 'T'],
  [['serves'], 'A'],
  ['A', 'I', ['and', 'a'], 'P', ['of'], 'I'],
  [['top', 'with'], 'A', 'P', ['of'], 'I'],
  [['simmer', 'the'], 'I', ['for'], 'A', 'T', [',', 'then', 'add'], 'A', 'U', 'I'],
]

function pick<T>(random: Random, list: readonly T[]): T {
  const item = list[Math.floor(random() * list.length)]
  if (item === undefined) throw new Error('pick from an empty list')
  return item
}

function amount(random: Random): string {
  const roll = random()
  if (roll < 0.15) return pick(random, words)
  if (roll < 0.55) return String(1 + Math.floor(random() * 9))
  if (roll < 0.8) return String(10 + Math.floor(random() * 90))
  return String(100 + Math.floor(random() * 900))
}

function line(random: Random): Example {
  const text: string[] = []
  const gold: string[] = []
  const push = (word: string, tag: string) => {
    // A made-up word in place of an `other` word, so a word the model never saw leans to `other`.
    const made = tag === 'other' && random() < 0.15 ? `${pick(random, syllables)}${pick(random, syllables)}` : word
    for (const token of tokenize(made)) {
      text.push(token.text)
      gold.push(tag)
    }
  }
  for (const part of pick(random, templates)) {
    if (part === 'A') push(amount(random), 'amount')
    else if (part === 'U') push(pick(random, units), 'unit')
    else if (part === 'P') push(pick(random, pieces), 'unit')
    else if (part === 'T') push(pick(random, times), 'unit')
    else if (part === 'I') push(pick(random, items), 'other')
    else for (const word of part) push(word, 'other')
  }
  return { input: text.join(' '), gold }
}

/** The recipe lines of one split. */
export function rows(split: 'train' | 'dev', random: Random): Example[] {
  return Array.from({ length: split === 'train' ? 1200 : 200 }, () => line(random))
}
