import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

// The store-price page must date the price it shows, like every other
// price page: the standard PriceAge line fed by the answer's
// prices_as_of, with an unknown time said out loud by PriceAge itself
// rather than the page staying silent.
const page = readFileSync(new URL('../src/pages/StoreDetail.tsx', import.meta.url), 'utf8')

test('store price page renders the price-age line from prices_as_of', () => {
  assert.match(page, /PriceAge/)
  assert.match(page, /<PriceAge iso=\{typeof price\.prices_as_of === 'string' \? price\.prices_as_of : null\} \/>/)
})
