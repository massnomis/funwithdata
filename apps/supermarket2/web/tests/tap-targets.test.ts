import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

// 44px is the smallest comfortable tap target. Chips, segmented choices,
// sort headings and the map zoom buttons used to sit below it, which is
// hardest on the phone visitors this site is built for.
const css = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')
const blocks = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
  selector: m[1].trim(),
  body: m[2],
}))

test('no tappable control is shorter than 44px', () => {
  for (const { selector, body } of blocks) {
    const min = body.match(/min-height:\s*(\d+)px/)
    if (min) assert.ok(Number(min[1]) >= 44, `${selector} is ${min[1]}px tall`)
  }
})

test('the controls that were under 44px now reach it', () => {
  const reaches = (needle: string) =>
    blocks.some((b) => b.selector.includes(needle) && /min-height:\s*44px/.test(b.body))
  for (const needle of [
    "input[type='search']",
    'button.primary',
    'button.link-button',
    '.examples a',
    '.segmented span',
    'button.sort',
    '.place-options li',
    '.back',
  ]) {
    assert.ok(reaches(needle), `${needle} has no 44px min-height`)
  }
})

test('map zoom buttons are 44 by 44', () => {
  const zoom = blocks.find((b) => b.selector === '.map-zoom button')
  assert.ok(zoom, 'map zoom rule missing')
  assert.match(zoom.body, /width:\s*44px/)
  assert.match(zoom.body, /height:\s*44px/)
})
