import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { normalizeBasket, nothingPriced } from '../src/lib/basket.ts'

const page = readFileSync(new URL('../src/pages/Basket.tsx', import.meta.url), 'utf8')

test('an answer with no compared store is recognised as nothing priced', () => {
  assert.equal(nothingPriced(normalizeBasket({ stores: [], typical_total: 0 })), true)
  assert.equal(nothingPriced(normalizeBasket({ stores: [{ store_id: 'a' }], typical_total: 10 })), false)
})

test('the page says so with a next step, and never shows a zero typical total', () => {
  assert.match(page, /No store could be priced for this list\./)
  assert.match(page, /compare again/)
  assert.match(page, /result\.typical_total > 0 \? money\(result\.typical_total\) : '—'/)
})
