import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

// Who sells what shows price levels, so the page must date them with the
// standard PriceAge line fed by the API's prices_as_of, like Popular does.
const page = readFileSync(new URL('../src/pages/Assortment.tsx', import.meta.url), 'utf8')
const api = readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8')

test('assortment page dates its price levels', () => {
  assert.match(page, /<PriceAge iso=\{data\.prices_as_of\} \/>/)
  assert.match(api, /prices_as_of: string \| null\n {10}items_compared/)
})
