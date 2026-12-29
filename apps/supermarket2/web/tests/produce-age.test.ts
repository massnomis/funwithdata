import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

// In season and Exotic fruit show shelf prices; both pages must date them
// where they stand (PriceAge says the collection time out loud, including
// "we don't know"), and Exotic must date its wholesale side separately.
const season = readFileSync(new URL('../src/pages/Season.tsx', import.meta.url), 'utf8')
const exotic = readFileSync(new URL('../src/pages/Exotic.tsx', import.meta.url), 'utf8')
const api = readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8')

test('in season dates its prices, list and item alike', () => {
  assert.match(season, /<PriceAge iso=\{data\.prices_as_of\} \/>/)
  assert.match(season, /<PriceAge iso=\{detail\.prices_as_of\} \/>/)
})

test('exotic fruit dates shelf and wholesale prices separately', () => {
  assert.match(exotic, /<PriceAge iso=\{data\.prices_as_of\} \/>/)
  assert.match(exotic, /<PriceAge iso=\{detail\.prices_as_of\} \/>/)
  assert.match(exotic, /wholesale_as_of/)
  assert.match(exotic, /Tzrifin market survey/)
})

test('the API types carry both clocks', () => {
  assert.match(api, /prices_as_of: string \| null/)
  assert.match(api, /wholesale_as_of: string \| null/)
})
