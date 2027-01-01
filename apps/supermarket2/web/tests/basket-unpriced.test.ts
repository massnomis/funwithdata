import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { cheapestBasket, price, pricedCount } from '../src/lib/basket.ts'

const page = readFileSync(new URL('../src/pages/Basket.tsx', import.meta.url), 'utf8')

test('an item no store prices (stores 0) is not counted as priced', () => {
  const items = [{ label: 'milk', stores: 3 }, { label: 'ghost', stores: 0 }, { label: 'bread', stores: 1 }]
  assert.equal(pricedCount(items), 2)
  assert.equal(items.length - pricedCount(items), 1)
})

test('a missing, zero or negative total is unknown, never a free basket', () => {
  assert.equal(price(undefined), null)
  assert.equal(price(null), null)
  assert.equal(price(''), null)
  assert.equal(price(0), null)
  assert.equal(price(-4), null)
  assert.equal(price(Number.NaN), null)
  assert.equal(price('12.5'), 12.5)
})

test('a zero-total store never wins cheapest', () => {
  const stores = [
    { store_id: 'zero', est_total: 0, carried: 2, stale: false },
    { store_id: 'real', est_total: 9, carried: 2, stale: false },
  ]
  assert.equal(cheapestBasket(stores, 2)?.store.store_id, 'real')
})

test('an unpriced item blocks any complete (cheapest) claim', () => {
  // Two items are priced by a store, but the list has three: the gate uses the full count.
  const stores = [{ store_id: 'a', est_total: 10, carried: 2, stale: false }]
  assert.equal(cheapestBasket(stores, 3)?.complete, false)
  assert.equal(cheapestBasket(stores, 2)?.complete, true)
})

test('headline names unpriced items as having no price at any store, not a store gap', () => {
  assert.match(page, /no current price at any store/)
  assert.match(page, /not a store gap/)
})

test('closest-estimate wording counts against the priced items', () => {
  assert.match(page, /It lists \$\{count\(Number\(answer\.store\.carried\)\)\} of \$\{count\(priced\)\} priced items/)
  assert.match(page, /lists \$\{count\(Number\(best\.carried\)\)\} of \$\{count\(priced\)\}/)
})

test('visitor counts use priced items, not the full list', () => {
  assert.match(page, /const priced = pricedCount\(result\.items\)/)
  assert.match(page, /const unpriced = result\.items\.length - priced/)
  assert.match(page, /<Stat label="Items priced" value=\{count\(priced\)\} \/>/)
  assert.match(page, /items=\{priced\}/)
  assert.match(page, /Citation: ZionData Basket Map, \{count\(priced\)\} items compared/)
})

test('cheapestBasket still gates on the full item count', () => {
  assert.match(page, /cheapestBasket\(result\.stores, result\.items\.length\)/)
})

test('undated count excludes unpriced items and hides at zero', () => {
  assert.match(page, /const undated = Math\.max\(0, result\.undated_barcodes - unpriced\)/)
  assert.match(page, /undated > 0 && ` \$\{count\(undated\)\} item\(s\) have no collection date\.`/)
})

test('"items no store prices are left out" appears in lede, source caveat and About caveats', () => {
  const phrase = /items no store prices are left out/gi
  assert.ok((page.match(phrase) ?? []).length >= 3)
})
