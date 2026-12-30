import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  branchPriceDate,
  cheapestBasket,
  decodeBasket,
  encodeBasket,
  missingCount,
  normalizeBasket,
  rankCompleteFirst,
  readBasket,
} from '../src/lib/basket.ts'
import { compareValues, filterRows, pageOf, sortRows } from '../src/lib/table.ts'
import { ageDays, ageLabel, listAge, priceAge, priceRange } from '../src/lib/age.ts'
import { gapPct } from '../src/lib/gap.ts'

// What the API running before areas and neighbourhoods returns for POST /api/basket.
const oldApi = { items: [{}], typical_total: 10, missing_barcodes: [], stores: [{ store_id: 'a' }], banners: [], pairs: [] }

test('a basket answer without areas or neighbourhoods becomes empty lists, not a crash', () => {
  const r = normalizeBasket(oldApi)
  for (const key of ['areas', 'area_stores', 'hoods', 'all_hoods', 'hood_stores'] as const) assert.deepEqual(r[key], [])
  assert.equal(r.area, null)
  assert.equal(r.hood, null)
  assert.equal(r.hasPlaces, false)
  assert.equal(r.stores.length, 1)
  assert.equal(normalizeBasket({ ...oldApi, areas: [] }).hasPlaces, true)
})

test('a damaged saved basket is dropped line by line', () => {
  assert.deepEqual(readBasket('not json'), [])
  assert.deepEqual(readBasket('{"a":1}'), [])
  const good = { kind: 'product', label: 'Milk', qty: 2, barcodes: [1] }
  assert.deepEqual(readBasket(JSON.stringify([good, null, { label: 'x' }])), [good])
})

test('a list shared in the address bar comes back the same, and junk is dropped', () => {
  const lines = [
    { kind: 'product' as const, label: 'Milk 3%', qty: 2, barcodes: [7290004131074] },
    { kind: 'produce' as const, label: 'עגבניה', qty: 0.5, barcodes: [], key: 'tomato' },
  ]
  const code = encodeBasket(lines)
  assert.match(code, /^[A-Za-z0-9_-]+$/)
  assert.deepEqual(decodeBasket(code), lines)
  assert.deepEqual(decodeBasket(null), [])
  assert.deepEqual(decodeBasket(''), [])
  assert.deepEqual(decodeBasket('not-a-basket!!'), [])
  assert.deepEqual(decodeBasket(encodeBasket([])), [])
})

test('rows sort numbers as numbers, keep blanks last both ways', () => {
  const rows = [{ v: 10 }, { v: null }, { v: 9 }]
  assert.deepEqual(sortRows(rows, (r) => r.v, 'asc').map((r) => r.v), [9, 10, null])
  assert.deepEqual(sortRows(rows, (r) => r.v, 'desc').map((r) => r.v), [10, 9, null])
  assert.ok(compareValues('אבטיח', 'תפוח') < 0)
})

test('filtering needs every word, in any searched column', () => {
  const rows = [{ a: 'Shufersal Deal', b: 'Haifa' }, { a: 'Rami Levy', b: 'Haifa' }]
  assert.equal(filterRows(rows, 'haifa levy', [(r) => r.a, (r) => r.b]).length, 1)
  assert.equal(filterRows(rows, ' ', [(r) => r.a]).length, 2)
})

test('pages are clamped to the rows there are', () => {
  const rows = Array.from({ length: 120 }, (_, i) => i)
  assert.deepEqual([pageOf(rows, 9, 50).page, pageOf(rows, 9, 50).rows.length, pageOf(rows, 9, 50).pages], [2, 20, 3])
  assert.equal(pageOf([], 0, 50).pages, 1)
})

test('age is counted in days and worded plainly', () => {
  const now = Date.parse('2026-12-21T12:00:00Z')
  assert.equal(ageDays('2026-12-21T01:00:00Z', now), 0)
  assert.equal(ageDays('2026-11-21T12:00:00Z', now), 30)
  assert.equal(ageDays(null, now), null)
  assert.equal(ageDays('nonsense', now), null)
  assert.equal(ageLabel(0), 'today')
  assert.equal(ageLabel(1), 'yesterday')
  assert.equal(ageLabel(75), '2 months ago')
})

test('unknown price age is said out loud, not silence', () => {
  const unknown = "We don't know when these prices were collected."
  assert.equal(priceAge(null), unknown)
  assert.equal(priceAge(undefined), unknown)
  assert.equal(priceAge('not a date'), unknown)
  const now = Date.parse('2026-12-26T14:30:00Z')
  assert.match(priceAge('2026-12-26T09:30:00Z', now), /^Prices as of .* \(5 hours ago\)\.$/)
  assert.match(priceAge('2026-12-20T14:30:00Z', now), /over three days old/)
})

test('price age steps at 26 hours, 72 hours and 7 days', () => {
  const now = Date.parse('2026-12-26T12:00:00Z')
  const at = (hours: number) => priceAge(new Date(now - hours * 3_600_000).toISOString(), now)
  assert.doesNotMatch(at(26), / old/)
  assert.match(at(27), /over a day old/)
  assert.match(at(72), /over a day old/)
  assert.match(at(73), /over three days old/)
  assert.match(at(168), /over three days old/)
  assert.match(at(169), /over a week old/)
})

test('a date range is worded only when oldest and newest differ', () => {
  assert.equal(
    priceRange('2026-12-26T06:00:00Z', '2026-12-28T06:00:00Z'),
    'Dated prices behind this total range from 26 Dec 2026, 08:00 Israel time to 28 Dec 2026, 08:00 Israel time.',
  )
  assert.equal(priceRange('2026-12-26T06:00:00Z', '2026-12-26T06:00:30Z'), null)
  assert.equal(priceRange(null, '2026-12-28T06:00:00Z'), null)
  assert.equal(priceRange('2026-12-26T06:00:00Z', undefined), null)
})


test('gap is a plain percentage between cheapest and dearest, or nothing', () => {
  assert.equal(gapPct(2.5, 4.0), 60)
  assert.equal(gapPct(4, 4), 0)
  assert.equal(gapPct(null, 4), null)
  assert.equal(gapPct(4, 2), null)
  assert.equal(gapPct(0, 4), null)
})


test('basket stores rank complete first, then cheapest, and keep the missing count', () => {
  const stores = [
    { store_id: 'partial-cheap', carried: 2, est_total: 50 },
    { store_id: 'complete-dear', carried: 3, est_total: 70 },
    { store_id: 'complete-cheap', carried: 3, est_total: 60 },
  ]
  const ranked = rankCompleteFirst(stores, 3)
  assert.deepEqual(
    ranked.map((s) => s.store_id),
    ['complete-cheap', 'complete-dear', 'partial-cheap'],
  )
  assert.equal(missingCount(stores[0], 3), 1)
  assert.equal(missingCount(stores[2], 3), 0)
  // Missing counts never go negative on odd server data, and empty input is not a crash.
  assert.equal(missingCount({ carried: 5 }, 3), 0)
  assert.equal(missingCount({}, 3), 3) // unknown carried is not complete
})

test('the cheapest basket answer prefers a store that lists every item', () => {
  const stores = [
    { store_id: 'partial-cheap', carried: 2, est_total: 50 },
    { store_id: 'complete-dear', carried: 3, est_total: 70 },
    { store_id: 'complete-cheap', carried: 3, est_total: 60 },
  ]
  const answer = cheapestBasket(stores, 3)
  assert.ok(answer)
  assert.equal(answer.complete, true)
  assert.equal(answer.missing, 0)
  assert.equal(answer.store.store_id, 'complete-cheap')
  // Nobody lists everything: cheapest overall, with its missing count shown.
  const none = cheapestBasket([{ store_id: 'a', carried: 1, est_total: 20 }], 3)
  assert.ok(none)
  assert.equal(none.complete, false)
  assert.equal(none.missing, 2)
  assert.equal(cheapestBasket([], 3), null)
  assert.equal(cheapestBasket([{ store_id: 'x', carried: 1, est_total: null }], 3), null)
})

test('a branch price date uses the row when the server sends one, else the basket date', () => {
  assert.equal(branchPriceDate({ prices_as_of: '2026-12-01T10:00:00Z' }, '2026-11-01T00:00:00Z'), '2026-12-01T10:00:00Z')
  assert.equal(branchPriceDate({ updated: '2026-12-02T00:00:00Z' }, null), null) // not a price date
  assert.equal(branchPriceDate({}, '2026-11-01T00:00:00Z'), '2026-11-01T00:00:00Z')
  assert.equal(branchPriceDate({}, null), null)
  assert.equal(branchPriceDate({ price_date: '' }, null), null)
})

test('a search list is dated as a list, never as prices', () => {
  const now = Date.parse('2026-12-28T20:00:00Z')
  const text = listAge('2026-12-28T03:05:39Z', now)
  assert.match(text, /^Product list collected /)
  assert.match(text, /17 hours ago/)
  assert.doesNotMatch(text, /Prices as of/)
  assert.match(listAge(null, now), /don't know when this product list was collected/)
})
