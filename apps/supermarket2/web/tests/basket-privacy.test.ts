import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

// The basket list is saved in this browser (localStorage), priced by
// sending its items to the API on compare, and carried in a share link.
// The page must say so where the visitor compares and shares, instead of
// leaving them to guess whether they need an account or where the list went.
const page = readFileSync(new URL('../src/pages/Basket.tsx', import.meta.url), 'utf8')

test('basket page says the list is saved in this browser, not in an account', () => {
  assert.match(page, /Your list is saved in this browser, not in an account\./)
  assert.match(page, /Comparing sends its items to Basket Map to price/)
  assert.match(page, /a share link carries the list in the link itself/)
})

test('the saved-in-browser line is for the visitor own list, and the link warnings stay', () => {
  assert.match(page, /\{!fromLink && \(/)
  assert.match(page, /This list came from a link\. It is not saved in this browser until you change it\./)
  assert.match(page, /anyone with the link sees this list/)
})
