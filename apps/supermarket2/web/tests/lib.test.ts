import assert from 'node:assert/strict'
import { test } from 'node:test'
import { normalizeBasket, readBasket } from '../src/lib/basket.ts'
import { compareValues, filterRows, pageOf, sortRows } from '../src/lib/table.ts'
import { ageDays, ageLabel, priceAge } from '../src/lib/age.ts'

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
