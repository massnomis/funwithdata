import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  addToBasket,
  branchPriceDate,
  cheapestBasket,
  decodeBasket,
  encodeBasket,
  missingCount,
  normalizeBasket,
  readBasket,
} from '../src/lib/basket.ts'
import { listAge, priceAge } from '../src/lib/age.ts'
import { filterRows } from '../src/lib/table.ts'

// The visitor path end to end, on fixture data only (no live API):
// search, pick three items (one with no typical price), add them to the
// basket, share the list, and read the cheapest-store answer — including
// a store that misses an item and prices collected days ago, which must
// be said out loud, never presented as fresh or complete.
const NOW = Date.parse('2026-12-29T12:00:00Z')
const STALE = '2026-12-24T12:00:00Z' // five days before NOW

// Shape of GET /api/search: a product list, dated as a list; the typical
// prices inside it carry their own, older, collection time.
const searchAnswer = {
  query: 'milk',
  count: 3,
  source: 'search',
  results_as_of: '2026-12-29T05:05:00Z',
  prices_as_of: STALE,
  results: [
    { barcode: '7290000000001', name: 'חלב 3% 1 ליטר', manufacturer: 'תנובה', feeds: 9, stores: 210, typical: 7.1 },
    { barcode: '7290000000002', name: 'לחם אחיד פרוס', manufacturer: '', feeds: 8, stores: 180, typical: 6.9 },
    // No typical price collected for this one: shown without a price,
    // never with an invented one.
    { barcode: '7290000000003', name: 'ביצים L 12 יחידות', manufacturer: '', feeds: 4, stores: 40, typical: null },
  ],
}

// Shape of POST /api/basket for those three items: the cheapest store
// misses the eggs, one barcode has no price anywhere, and the prices
// are five days old.
const basketAnswer = {
  items: searchAnswer.results.map((r) => ({ barcode: Number(r.barcode), label: r.name, typical: r.typical })),
  typical_total: 14.0,
  missing_barcodes: [7290000000003],
  prices_as_of: STALE,
  undated_barcodes: 1,
  areas: [],
  stores: [
    { store_id: 'partial-cheap', banner: 'Cheap', carried: 2, est_total: 13.5 },
    { store_id: 'complete', banner: 'Full', carried: 3, est_total: 15.2 },
    { store_id: 'no-total', banner: 'Broken', carried: 3, est_total: null },
  ],
  banners: [],
  pairs: [],
}

function stubStorage() {
  const map = new Map<string, string>()
  ;(globalThis as Record<string, unknown>).localStorage = {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => void map.set(k, v),
  }
  return map
}

test('visitor: search finds Hebrew items, one without a price, dated honestly', () => {
  const hits = filterRows(searchAnswer.results, 'חלב', [(r) => r.name, (r) => r.manufacturer])
  assert.deepEqual(hits.map((r) => r.barcode), ['7290000000001'])
  assert.equal(searchAnswer.results[2].typical, null) // missing price stays missing
  // The list is from this morning; the prices in it are five days old.
  // Each line dates only what it names.
  assert.match(listAge(searchAnswer.results_as_of, NOW), /^Product list collected /)
  assert.match(priceAge(searchAnswer.prices_as_of, NOW), /over three days old/)
  assert.match(priceAge(null, NOW), /don't know when these prices were collected/)
})

test('visitor: three searched items go into the basket and survive sharing', () => {
  const saved = stubStorage()
  for (const r of searchAnswer.results) addToBasket(r.barcode, r.name)
  addToBasket(searchAnswer.results[0].barcode, searchAnswer.results[0].name) // again: qty, not a duplicate line
  const lines = readBasket(saved.get('supermarket2.basket') ?? null)
  assert.equal(lines.length, 3)
  assert.deepEqual(lines.map((l) => l.qty), [2, 1, 1])
  assert.deepEqual(decodeBasket(encodeBasket(lines)), lines)
})

test('visitor: basket answer prefers the complete store and says what is missing and stale', () => {
  const r = normalizeBasket(basketAnswer)
  assert.deepEqual(r.missing_barcodes, [7290000000003])
  assert.equal(r.undated_barcodes, 1)
  assert.equal(r.prices_as_of, STALE)
  assert.equal(r.prices_newest, null) // not sent stays unknown
  assert.equal(normalizeBasket({ ...basketAnswer, prices_newest: STALE }).prices_newest, STALE)

  const answer = cheapestBasket(r.stores, r.items.length)
  assert.ok(answer)
  assert.equal(answer.store.store_id, 'complete') // not the cheaper store missing the eggs
  assert.equal(answer.complete, true)
  assert.equal(answer.missing, 0)
  assert.equal(missingCount(r.stores[0], r.items.length), 1) // the partial store's gap is kept, not hidden

  // No per-branch date from the server: the basket-wide stale date is
  // what the total is dated with, and it reads as stale.
  const date = branchPriceDate(answer.store, r.prices_as_of)
  assert.equal(date, STALE)
  assert.match(priceAge(date, NOW), /Prices as of .*over three days old/)

  // Nobody lists everything and one total is unusable: cheapest usable
  // store wins, with its missing count attached; no usable total, no answer.
  const partial = cheapestBasket([r.stores[0], r.stores[2]], r.items.length)
  assert.equal(partial?.store.store_id, 'partial-cheap')
  assert.equal(partial?.complete, false)
  assert.equal(partial?.missing, 1)
  assert.equal(cheapestBasket([r.stores[2]], r.items.length), null)
  assert.equal(cheapestBasket([], 3), null)
})
