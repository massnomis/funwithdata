import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { cheapestBasket, isStale, normalizeBasket, rankCompleteFirst } from '../src/lib/basket.ts'

const page = readFileSync(new URL('../src/pages/Basket.tsx', import.meta.url), 'utf8')

test('stale store never silently wins cheapest', () => {
  const stores = [
    { store_id: 'stale', est_total: 5, carried: 2, stale: true },
    { store_id: 'fresh', est_total: 9, carried: 2, stale: false },
  ]
  assert.equal(cheapestBasket(stores, 2)?.store.store_id, 'fresh')
  assert.deepEqual(rankCompleteFirst(stores, 2).map((s) => s.store_id), ['fresh', 'stale'])
  assert.equal(isStale(stores[0]), true)
})

test('all stale: cheapest still answers, flagged stale', () => {
  const stores = [
    { store_id: 'b', est_total: 9, carried: 1, stale: true },
    { store_id: 'a', est_total: 5, carried: 1, stale: true },
  ]
  assert.equal(cheapestBasket(stores, 1)?.store.store_id, 'a')
})

test('normalize carries stale fields, older servers default fresh', () => {
  const r = normalizeBasket({ prices_stale: true, stale_stores: 3, stale_days: 7 })
  assert.equal(r.prices_stale, true)
  assert.equal(r.stale_stores, 3)
  assert.equal(normalizeBasket({}).prices_stale, false)
})

test('answer dates the total prominently and warns when stale', () => {
  assert.match(page, /Prices as of \{result\.prices_as_of/)
  assert.match(page, /Stale prices:/)
  assert.match(page, /stale-badge/)
})

test('unknown price shows unknown, never None or ₪0', () => {
  assert.match(page, /price unknown — left out of totals/)
  assert.doesNotMatch(page, /money\(Number\(it\.typical\)\) <span/)
})

test('legend and price figures are bidi-isolated for RTL', () => {
  assert.match(page, /<bdi dir="ltr">\s*cheaper/)
  assert.match(page, /<bdi dir="ltr">\{money\(Number\(s\.est_total\)\)\}<\/bdi>/)
})
