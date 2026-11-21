import { describe, expect, it } from 'vite-plus/test'
import { bannedLines } from '../../scripts/leak.ts'

// Built from parts, so this file does not match the check it tests.
const name = ['j', 'e', 'v'].join('')

describe('pnpm leak', () => {
  it('flags a banned name in plain text, in any case', () => {
    expect(bannedLines(`first line\nmade by ${name.toUpperCase()} and friends\n`)).toEqual([2])
  })

  it('ignores a banned name that turns up by chance inside a long base64 run, such as promoted weights', () => {
    const run = `${'A'.repeat(80)}${name.toUpperCase()}${'gI'.repeat(40)}`
    expect(bannedLines(`export const weightsBase64: string =\n  '${run}'\n`)).toEqual([])
  })

  it('still flags a banned name next to a base64 run, and inside a short one', () => {
    expect(bannedLines(`'${'A'.repeat(130)}' // ${name}`)).toEqual([1])
    expect(bannedLines(`id ${'A'.repeat(20)}${name}${'B'.repeat(20)}`)).toEqual([1])
  })
})
