import assert from 'node:assert/strict'
import { test } from 'node:test'
import { MAX_ZOOM, areaFill, countColor, fitView, lonLatBox, mapHeight, osmTiles, panView, priceColor, ringPath, uppAt, zoomOf, zoomView } from '../src/geo.ts'
import { matchPlaces } from '../src/placeSearch.ts'

const country = fitView(lonLatBox([34.2, 29.45, 35.95, 33.35]), 700, 420)

test('zooming in reaches street level and stops at the limit', () => {
  let view = country
  for (let i = 0; i < 40; i++) view = zoomView(view, 2)
  assert.ok(Math.abs(zoomOf(view.upp) - MAX_ZOOM) < 1e-9)
  assert.ok(MAX_ZOOM >= 18)
})

test('zoom keeps the point under the pointer in place', () => {
  const next = zoomView(country, 2, 100, -50)
  assert.ok(Math.abs(country.cx + 100 * country.upp - (next.cx + 100 * next.upp)) < 1e-9)
  assert.ok(Math.abs(country.cy - 50 * country.upp - (next.cy - 50 * next.upp)) < 1e-9)
})

test('dragging moves the map with the pointer', () => {
  assert.equal(panView(country, 10, 0).cx, country.cx - 10 * country.upp)
})

test('tiles at street zoom are street tiles and stay few', () => {
  const tiles = osmTiles({ ...country, upp: uppAt(18) }, 700, 420)
  assert.ok(tiles.length > 0 && tiles.length <= 16)
  assert.ok(tiles.every((t) => t.key.startsWith('18/')))
})

test('outline paths keep street precision', () => {
  // Two points about 10 m apart must not collapse into one.
  const [a, b] = ringPath([[34.78, 32.08], [34.7801, 32.08]]).slice(1, -1).split('L')
  assert.notEqual(a, b)
})

test('places are found by Hebrew or English name and town', () => {
  const base = { area_id: 'r1', hood: null, name_he: '', town: '', town_en: '', stores: 1, bbox: [] }
  const places = [
    { ...base, kind: 'town' as const, name: 'Haifa', name_he: 'חיפה', stores: 9 },
    { ...base, kind: 'hood' as const, hood: 7, name: 'הדר', name_he: 'הדר', town: 'חיפה', town_en: 'Haifa' },
  ]
  assert.deepEqual(matchPlaces(places, 'haifa').map((p) => p.kind), ['town', 'hood'])
  assert.deepEqual(matchPlaces(places, 'הדר haifa').map((p) => p.hood), [7])
  assert.deepEqual(matchPlaces(places, 'akko'), [])
})

test('a wide map is taller, so it is not mostly the neighbouring countries', () => {
  assert.equal(mapHeight(360), 420)
  assert.equal(mapHeight(680), 600)
})

test('colours: cheap green, dear red, amber middle, grey no-data; counts reversed', () => {
  assert.equal(priceColor(0), 'rgb(15, 122, 69)')
  assert.equal(priceColor(1), 'rgb(214, 59, 59)')
  assert.equal(priceColor(0.5), 'rgb(242, 193, 78)')
  assert.equal(priceColor(null), '#8a8a8a')
  assert.equal(countColor(0), 'rgb(214, 59, 59)') // few stores = red
  assert.equal(countColor(1), 'rgb(15, 122, 69)') // many stores = green
})

test('area fills: choropleth solid (grey = no data), dot-map areas translucent', () => {
  const base = { quiet: false, tiles: true, close: false }
  // Choropleth: filled solid, missing solid grey.
  assert.deepEqual(areaFill('#0f7a45', { ...base, choropleth: true }), { fill: '#0f7a45', fillOpacity: 1 })
  assert.deepEqual(areaFill(undefined, { ...base, choropleth: true }), { fill: '#8a8a8a', fillOpacity: 1 })
  // Dot map: unfilled areas are a translucent wash, never opaque grey.
  const dot = areaFill(undefined, { ...base, choropleth: false })
  assert.notEqual(dot.fill, '#8a8a8a')
  assert.ok(dot.fillOpacity < 1)
  assert.ok(areaFill(undefined, { ...base, choropleth: false, close: true }).fillOpacity < dot.fillOpacity)
  // Quiet outlines stay transparent.
  assert.equal(areaFill(undefined, { ...base, choropleth: false, quiet: true }).fill, 'transparent')
})
