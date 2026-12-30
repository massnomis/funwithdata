import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const basket = readFileSync(new URL('../src/pages/Basket.tsx', import.meta.url), 'utf8')
const product = readFileSync(new URL('../src/pages/Product.tsx', import.meta.url), 'utf8')

test('the cheapest basket total carries its collection date beside it', () => {
  const answer = basket.slice(basket.indexOf('className="answer"'), basket.indexOf('<Stats>'))
  assert.match(answer, /priceAge\(result\.prices_as_of\)/)
})

test('the answer keeps the oldest date as headline and adds the range', () => {
  const answer = basket.slice(basket.indexOf('className="answer"'), basket.indexOf('<Stats>'))
  assert.match(answer, /priceRange\(result\.prices_as_of, result\.prices_newest\)/)
  assert.doesNotMatch(basket, /priceAge\(result\.prices_newest\)/)
})

test('the copy does not claim the chains publish no per-branch date', () => {
  assert.doesNotMatch(basket, /publish\s+no\s+per-branch/)
})

test('the basket date is described as behind the cheapest basket, not the whole list', () => {
  assert.match(basket, /oldest price behind the cheapest basket/)
  assert.doesNotMatch(basket, /oldest price in this basket/)
})

test('a cheapest store in Eilat says why it can look cheapest', () => {
  assert.match(product, /Eilat/)
  assert.match(product, /no VAT/)
})

test('price ranges are bidi-isolated so Hebrew pages do not reverse them', () => {
  assert.match(product, /dir="ltr">\{money\(b\.min\)\} – \{money\(b\.max\)\}/)
})
