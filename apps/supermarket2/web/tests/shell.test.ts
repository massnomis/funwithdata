import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

// Before JavaScript runs, the page itself must say what Basket Map does,
// where the prices come from, and offer a search that already works:
// the form GETs /search?q=..., which the search page reads on load.
const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
const shell = page.slice(page.indexOf('<div id="root">')).split('<script')[0]

test('static shell explains Basket Map and names its source', () => {
  assert.match(shell, /Search a product, price a whole basket/)
  assert.match(shell, /cheapest supermarkets near you/)
  assert.match(shell, /chains' own published files/)
  assert.match(shell, /Open Israeli Supermarkets API/)
  assert.match(shell, /each price shows when it was collected/)
})

test('static shell search works before the app loads', () => {
  assert.match(shell, /<form action="\/search" method="get" role="search"/)
  assert.match(shell, /<input[^>]*name="q"/)
  assert.match(shell, /Compare prices/)
})

test('static shell has a retry and a no-JavaScript note', () => {
  assert.match(shell, /Loading Israel grocery prices/)
  assert.match(shell, /try again/)
  assert.match(shell, /<noscript>/)
  assert.match(shell, /needs JavaScript to show prices/)
})
