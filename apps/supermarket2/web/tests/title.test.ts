import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { HOME_TITLE, pageTitle } from '../src/lib/title.ts'

// The served page and the loaded app must name the site the same way, so
// the live build can be matched to the clone by its title alone.
const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8')

test('static title and og:title are the home title the app sets', () => {
  assert.equal(page.match(/<title>([^<]*)<\/title>/)?.[1], HOME_TITLE)
  assert.equal(page.match(/property="og:title" content="([^"]*)"/)?.[1], HOME_TITLE)
  assert.equal(pageTitle('/', 'Overview'), HOME_TITLE)
})

test('sub-pages keep their label, unknown routes fall back to the home title', () => {
  assert.equal(pageTitle('/basket', 'Basket'), 'Basket · Basket Map')
  assert.equal(pageTitle('/search', 'Compare prices'), 'Compare prices · Basket Map')
  assert.equal(pageTitle('/no-such-page', undefined), HOME_TITLE)
})
