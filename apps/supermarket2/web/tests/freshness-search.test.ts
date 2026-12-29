import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { israelWhen, listAge, priceAge } from '../src/lib/age.ts'

// Freshness clocks are Israel collection times. Rendered in the visitor's
// own timezone with no label, a UTC browser showed "06:24 (under an hour
// ago)" at 08:50 Israel time — the age was right and the clock read wrong.
// Every dated line therefore pins Asia/Jerusalem and says so, whatever
// timezone the browser (or this test runner) is in.
test('price and list clocks read in Israel time, labelled', () => {
  const now = Date.parse('2026-12-29T06:50:00Z') // 08:50 in Israel
  assert.equal(
    priceAge('2026-12-29T06:24:00Z', now),
    'Prices as of 29 Dec 2026, 08:24 Israel time (under an hour ago).',
  )
  assert.match(
    listAge('2026-12-28T03:05:39Z', now),
    /^Product list collected 28 Dec 2026, 05:05 Israel time \(28 hours ago\)\./,
  )
  // Summer time too: July in Israel is UTC+3, not the winter UTC+2.
  assert.match(priceAge('2026-07-01T09:00:00Z', Date.parse('2026-07-01T10:00:00Z')), /12:00 Israel time/)
})

test('the shared when() clock is Israel time too', () => {
  assert.equal(israelWhen('2026-12-29T06:24:00Z'), '29 Dec 2026, 08:24 Israel time')
  assert.equal(israelWhen(null), null)
  assert.equal(israelWhen(undefined), null)
  assert.equal(israelWhen('not a date'), null)
  // api.ts when() must delegate to the same formatter, not format its own
  // visitor-local clock (api.ts itself is not node-importable in tests).
  const api = readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8')
  assert.match(api, /export const when = \(iso: string \| null \| undefined\) => israelWhen\(iso\) \?\? '—'/)
})

// A search row only carries a typical price when the product is in the
// collected catalogue subset; plain staples can rank first with no price
// in the list at all. Silence there reads as "no price anywhere", so the
// row says where the price lives instead of inventing one.
test('a search row with no list price says to open it, not nothing', () => {
  const page = readFileSync(new URL('../src/pages/Search.tsx', import.meta.url), 'utf8')
  assert.match(page, /r\.typical \? ` · typical \$\{money\(r\.typical\)\}` : ' · open to compare prices'/)
})
